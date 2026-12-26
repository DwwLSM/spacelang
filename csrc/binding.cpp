#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>

#include "sp_codec_asm.hpp"
#include "vm.hpp"

namespace py = pybind11;

namespace {

struct NativeFallback : std::runtime_error {
    explicit NativeFallback(const std::string& msg) : std::runtime_error(msg) {}
};

inline void throw_fallback(const char* msg) {
    PyErr_Clear();
    throw NativeFallback(msg);
}

inline bool as_exact_i64(py::handle obj, std::int64_t& out) noexcept {
    if (PyBool_Check(obj.ptr()) || !PyLong_CheckExact(obj.ptr())) return false;
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(obj.ptr(), &overflow);
    if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = static_cast<std::int64_t>(v);
    return true;
}

inline bool as_any_i64(py::handle obj, std::int64_t& out) noexcept {
    if (!PyLong_Check(obj.ptr())) return false;
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(obj.ptr(), &overflow);
    if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
    }
    out = static_cast<std::int64_t>(v);
    return true;
}

inline bool as_unicode_utf8(py::handle obj, std::string& out) {
    if (!PyUnicode_Check(obj.ptr())) return false;
    Py_ssize_t size = 0;
    const char* data = PyUnicode_AsUTF8AndSize(obj.ptr(), &size);
    if (data == nullptr) {
        PyErr_Clear();
        return false;
    }
    out.assign(data, static_cast<std::size_t>(size));
    return true;
}

py::object to_py_program(const sp::IrProgram& prog) {
    py::object ir_mod = py::module_::import("spacelang.ir");
    py::object ProgramCls = ir_mod.attr("Program");
    py::object InstrCls = ir_mod.attr("Instr");
    py::object OPCls = ir_mod.attr("OP");

    py::dict names;
    for (const auto& kv : sp::ordered_names(prog)) {
        names[py::str(kv.first)] = py::int_(kv.second);
    }
    py::dict labels;
    for (const auto& kv : sp::ordered_labels(prog)) {
        labels[py::str(kv.first)] = py::int_(kv.second);
    }

    py::list instrs;
    for (const auto& ins : prog.instrs) {
        py::list args;
        if (ins.op == sp::IrOp::PUSH_STR) {
            std::vector<std::uint32_t> cps;
            if (!sp::validate_and_decode_utf8(ins.str_payload, &cps)) {
                throw py::value_error("invalid UTF-8 PUSH_STR payload");
            }
            args.append(py::int_(static_cast<long long>(cps.size())));
            for (std::uint32_t cp : cps) args.append(py::int_(static_cast<long long>(cp)));
        } else if (ins.has_big_int) {
            const std::string dec = ins.big_int.to_decimal_str();
            PyObject* big = PyLong_FromString(dec.c_str(), nullptr, 10);
            if (big == nullptr) throw py::error_already_set();
            args.append(py::reinterpret_steal<py::object>(big));
        } else {
            for (std::int64_t a : ins.args) args.append(py::int_(a));
        }
        py::object op_obj = OPCls(py::int_(static_cast<int>(ins.op)));
        py::object instr = InstrCls(op_obj, args, py::int_(ins.line));
        instrs.append(instr);
    }

    py::dict funcs;
    for (const auto& ins : prog.instrs) {
        if (ins.op != sp::IrOp::DEF || ins.args.empty()) continue;
        const std::int64_t fid = ins.args[0];
        const auto it = prog.funcs.find(fid);
        if (it != prog.funcs.end()) {
            funcs[py::int_(fid)] = py::make_tuple(
                py::int_(static_cast<long long>(it->second.first)),
                py::int_(static_cast<long long>(it->second.second))
            );
        }
    }

    py::list try_table;
    for (const auto& entry : prog.try_table) {
        try_table.append(py::make_tuple(
            py::int_(entry[0]), py::int_(entry[1]), py::int_(entry[2]), py::int_(entry[3])
        ));
    }

    return ProgramCls(instrs, names, labels, funcs, try_table);
}

void load_names_for_encode(py::handle program, sp::IrProgram& out) {
    py::object names_obj = py::getattr(program, "names");
    if (!names_obj) return;
    const int truthy = PyObject_IsTrue(names_obj.ptr());
    if (truthy < 0) throw py::error_already_set();
    if (!truthy) return;
    if (!PyDict_Check(names_obj.ptr())) throw_fallback("custom name table mapping unsupported");
    const int end_ip = static_cast<int>(
        out.instrs.empty() || out.instrs.back().op != sp::IrOp::HALT
            ? out.instrs.size() + 1
            : out.instrs.size()
    );
    py::dict d = py::reinterpret_borrow<py::dict>(names_obj);
    std::unordered_set<std::int64_t> used_ids;
    used_ids.reserve(static_cast<std::size_t>(PyDict_Size(d.ptr())));
    Py_ssize_t pos = 0;
    PyObject* key = nullptr;
    PyObject* val = nullptr;
    while (PyDict_Next(d.ptr(), &pos, &key, &val)) {
        if (PyBool_Check(val)) {
            // Python `NameTable` accepts bool (subclass of int); defer to Python serializer.
            throw_fallback("bool name table id");
        }
        if (!PyUnicode_Check(key)) {
            throw sp::CodecError(
                sp::CodecErrorKind::Encoding,
                0,
                end_ip,
                "invalid name table: name table entries must map strings to non-negative integers"
            );
        }
        std::string name;
        if (!as_unicode_utf8(key, name)) {
            throw_fallback("non-UTF-8 name table key");
        }
        if (!PyLong_Check(val)) {
            throw sp::CodecError(
                sp::CodecErrorKind::Encoding,
                0,
                end_ip,
                "invalid name table: name table entries must map strings to non-negative integers"
            );
        }
        int overflow = 0;
        const long long raw_id = PyLong_AsLongLongAndOverflow(val, &overflow);
        if (overflow > 0) {
            // Valid non-negative Python int > INT64_MAX: defer to Python JSON serializer for exact parity.
            throw_fallback("name table id exceeds int64");
        }
        if (overflow < 0 || (raw_id == -1 && PyErr_Occurred()) || raw_id < 0) {
            PyErr_Clear();
            throw sp::CodecError(
                sp::CodecErrorKind::Encoding,
                0,
                end_ip,
                "invalid name table: name table entries must map strings to non-negative integers"
            );
        }
        const std::int64_t id = static_cast<std::int64_t>(raw_id);
        if (out.names.contains(name) || !used_ids.insert(id).second) {
            throw sp::CodecError(
                sp::CodecErrorKind::Encoding,
                0,
                end_ip,
                "invalid name table: name table names and IDs must be unique"
            );
        }
        out.names[name] = id;
        out.name_order.emplace_back(name, id);
    }
}

void load_symbol_table(py::handle program, const char* attr, sp::IrProgram& out, bool is_names) {
    py::object table_obj = py::getattr(program, attr);
    if (!table_obj) return;
    if (!PyDict_Check(table_obj.ptr())) throw_fallback("symbol table must be a dict");
    py::dict d = py::reinterpret_borrow<py::dict>(table_obj);
    Py_ssize_t pos = 0;
    PyObject* key = nullptr;
    PyObject* val = nullptr;
    const char* kind = is_names ? ".name" : ".label";
    while (PyDict_Next(d.ptr(), &pos, &key, &val)) {
        if (!PyUnicode_Check(key)) {
            throw sp::CodecError(
                sp::CodecErrorKind::Value,
                std::string("invalid empty ") + kind + " in program table"
            );
        }
        std::string sym;
        if (!as_unicode_utf8(key, sym)) {
            throw sp::CodecError(
                sp::CodecErrorKind::Value,
                std::string("unsafe ") + kind + " cannot be represented in .spasm"
            );
        }
        std::int64_t idx = 0;
        if (PyBool_Check(val) || !as_any_i64(val, idx)) {
            throw_fallback("invalid symbol table value");
        }
        if (is_names) {
            out.names[sym] = idx;
            out.name_order.emplace_back(sym, idx);
        } else {
            out.labels[sym] = idx;
            out.label_order.emplace_back(sym, idx);
        }
    }
}

sp::IrProgram ir_from_py_program(
    py::handle program,
    bool need_names,
    bool need_labels,
    bool strict_encode,
    bool auto_compress = false
) {
    sp::IrProgram out;
    if (need_names) load_symbol_table(program, "names", out, true);
    if (need_labels) load_symbol_table(program, "labels", out, false);
    py::object instrs_obj = py::getattr(program, "instrs");
    if (!PyIter_Check(instrs_obj.ptr()) && !PySequence_Check(instrs_obj.ptr())) {
        throw_fallback("program.instrs is not iterable");
    }
    int ip = 0;
    for (py::handle item : py::reinterpret_borrow<py::iterable>(instrs_obj)) {
        py::object op_obj = py::getattr(item, "op");
        py::object args_obj = py::getattr(item, "args");
        py::object line_obj = py::getattr(item, "line");
        std::int64_t line_v = 0;
        if (PyBool_Check(line_obj.ptr()) || !as_any_i64(line_obj, line_v)
            || line_v < std::numeric_limits<int>::min()
            || line_v > std::numeric_limits<int>::max()) {
            throw_fallback("invalid instruction line");
        }
        const int line_i = static_cast<int>(line_v);
        std::int64_t op_v = 0;
        if (!as_any_i64(op_obj, op_v) || op_v < 0 || op_v >= 49) {
            if (strict_encode) {
                throw sp::CodecError(
                    sp::CodecErrorKind::Encoding,
                    line_i,
                    ip,
                    "unknown opcode " + py::str(op_obj).cast<std::string>()
                );
            }
            throw_fallback("invalid instruction opcode");
        }
        if (!PySequence_Check(args_obj.ptr())) throw_fallback("instruction args must be a sequence");
        py::sequence args_seq = py::reinterpret_borrow<py::sequence>(args_obj);
        const auto op = static_cast<sp::IrOp>(op_v);
        const sp::IrOpcodeMeta& meta = sp::kIrOpcodeTable[static_cast<std::size_t>(op_v)];
        sp::IrInstr ins;
        ins.op = op;
        ins.line = line_i;
        if (op == sp::IrOp::PUSH_STR) {
            const Py_ssize_t n = args_seq.size();
            if (n < 1) {
                if (strict_encode) {
                    throw sp::CodecError(sp::CodecErrorKind::Encoding, line_i, ip, "PUSH_STR requires a length");
                }
                throw_fallback("PUSH_STR requires a length");
            }
            std::int64_t count = 0;
            if (!as_exact_i64(args_seq[0], count)) {
                if (strict_encode) {
                    throw sp::CodecError(
                        sp::CodecErrorKind::Encoding,
                        line_i,
                        ip,
                        "PUSH_STR length must be an integer"
                    );
                }
                throw_fallback("PUSH_STR length must be an integer");
            }
            if (count < 0) {
                if (strict_encode) {
                    throw sp::CodecError(
                        sp::CodecErrorKind::Encoding,
                        line_i,
                        ip,
                        "PUSH_STR length may not be negative"
                    );
                }
                throw_fallback("PUSH_STR negative length");
            }
            if (n - 1 != count) {
                if (strict_encode) {
                    throw sp::CodecError(
                        sp::CodecErrorKind::Encoding,
                        line_i,
                        ip,
                        "PUSH_STR payload length mismatch"
                    );
                }
                throw_fallback("PUSH_STR payload length mismatch");
            }
            if (count > static_cast<std::int64_t>(sp::SP_MAX_STRING_CHUNK)) {
                if (strict_encode) {
                    throw sp::CodecError(
                        sp::CodecErrorKind::Encoding,
                        line_i,
                        ip,
                        "PUSH_STR length exceeds " + std::to_string(sp::SP_MAX_STRING_CHUNK)
                    );
                }
                throw_fallback("invalid PUSH_STR length");
            }
            ins.str_payload.reserve(static_cast<std::size_t>(count));
            for (Py_ssize_t i = 1; i < n; ++i) {
                std::int64_t cp = 0;
                if (!as_exact_i64(args_seq[i], cp) || cp < 0 || cp > 0x10FFFF) {
                    if (strict_encode) {
                        throw sp::CodecError(
                            sp::CodecErrorKind::Encoding,
                            line_i,
                            ip,
                            "PUSH_STR code points must be between 0 and 1114111"
                        );
                    }
                    throw_fallback("invalid PUSH_STR code point");
                }
                if (cp >= 0xD800 && cp <= 0xDFFF) {
                    if (strict_encode) {
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), "PUSH_STR code point U+%04X is a lone surrogate", static_cast<unsigned>(cp));
                        throw sp::CodecError(sp::CodecErrorKind::Encoding, line_i, ip, buf);
                    }
                    throw_fallback("surrogate PUSH_STR code point");
                }
                sp::append_utf8_cp(ins.str_payload, static_cast<std::uint32_t>(cp));
            }
        } else {
            const Py_ssize_t n = args_seq.size();
            if (n != static_cast<Py_ssize_t>(meta.arity)) {
                if (strict_encode) {
                    throw sp::CodecError(
                        sp::CodecErrorKind::Encoding,
                        line_i,
                        ip,
                        std::string("invalid argument count for ") + meta.name
                    );
                }
                throw_fallback("invalid argument count");
            }
            ins.args.reserve(static_cast<std::size_t>(meta.arity));
            for (Py_ssize_t i = 0; i < n; ++i) {
                py::handle arg_obj = args_seq[i];
                std::int64_t arg = 0;
                if (as_exact_i64(arg_obj, arg)) {
                    ins.args.push_back(arg);
                    continue;
                }
                if (op == sp::IrOp::PUSH_INT && PyLong_CheckExact(arg_obj.ptr())
                    && !PyBool_Check(arg_obj.ptr())) {
                    if (strict_encode && !auto_compress) {
                        throw sp::CodecError(
                            sp::CodecErrorKind::Encoding,
                            line_i,
                            ip,
                            "PUSH_INT value is outside int64 range"
                        );
                    }
                    PyObject* dec_obj = PyObject_Str(arg_obj.ptr());
                    if (dec_obj == nullptr) {
                        if (PyErr_ExceptionMatches(PyExc_ValueError)) {
                            if (strict_encode) {
                                PyErr_Clear();
                                throw sp::CodecError(
                                    sp::CodecErrorKind::Encoding,
                                    line_i,
                                    ip,
                                    "PUSH_INT value is outside int64 range"
                                );
                            }
                            throw_fallback("PUSH_INT exceeds Python int_max_str_digits");
                        }
                        throw py::error_already_set();
                    }
                    std::string dec;
                    const bool ok = as_unicode_utf8(py::handle(dec_obj), dec);
                    Py_DECREF(dec_obj);
                    if (!ok) throw_fallback("invalid PUSH_INT integer");
                    sp::BigInt big = sp::BigInt::from_string(dec, 10);
                    ins.big_int = std::move(big);
                    ins.has_big_int = true;
                    ins.args.push_back(0);
                    continue;
                }
                if (PyLong_CheckExact(arg_obj.ptr()) && !PyBool_Check(arg_obj.ptr())) {
                    // Valid Python int outside int64 range on a non-PUSH_INT opcode: defer to Python for exact diagnostics.
                    throw_fallback("instruction argument exceeds int64");
                }
                if (strict_encode) {
                    throw sp::CodecError(
                        sp::CodecErrorKind::Encoding,
                        line_i,
                        ip,
                        "instruction arguments must be integers"
                    );
                }
                throw_fallback("instruction arguments must be integers");
            }
        }
        out.instrs.push_back(std::move(ins));
        ++ip;
    }
    return out;
}

py::object py_assemble_spasm(const std::string& src) {
    return to_py_program(sp::assemble_spasm(src));
}

py::object py_decode_sp(const std::string& src) {
    return to_py_program(sp::decode_sp(src));
}

std::string py_encode_sp(py::handle program, bool include_names, bool auto_compress) {
    sp::IrProgram ir = ir_from_py_program(program, false, false, true, auto_compress);
    if (include_names) load_names_for_encode(program, ir);
    return sp::encode_sp(ir, include_names, auto_compress);
}

std::string py_disassemble_spasm(py::handle program, bool annotate) {
    sp::IrProgram ir = ir_from_py_program(program, true, true, false);
    return sp::disassemble_spasm(ir, annotate);
}

}  // namespace

PYBIND11_MODULE(_spacelang_cpp, module) {
    static pybind11::exception<NativeFallback> native_fallback_exc(
        module,
        "NativeFallbackError",
        PyExc_RuntimeError
    );

    pybind11::register_exception_translator([](std::exception_ptr ptr) {
        try {
            if (ptr) {
                std::rethrow_exception(ptr);
            }
        } catch (const spacelang::SandboxAbort& abort) {
            const auto errors = pybind11::module_::import("spacelang.errors");
            const auto exc = errors.attr("SandboxAbort")(abort.code, abort.what());
            PyErr_SetObject(reinterpret_cast<PyObject*>(Py_TYPE(exc.ptr())), exc.ptr());
        } catch (const NativeFallback& fb) {
            PyErr_SetString(native_fallback_exc.ptr(), fb.what());
        } catch (const sp::LegacyV0Signal& sig) {
            PyErr_SetString(native_fallback_exc.ptr(), sig.what());
        } catch (const sp::NameIdOverflowError& sig) {
            PyErr_SetString(native_fallback_exc.ptr(), sig.what());
        } catch (const sp::CodecError& err) {
            if (err.codec_kind == sp::CodecErrorKind::Value) {
                PyErr_SetString(PyExc_ValueError, err.err_msg.c_str());
                return;
            }
            const auto errors = pybind11::module_::import("spacelang.errors");
            const char* cls_name = (err.codec_kind == sp::CodecErrorKind::Lex)
                ? "LexError"
                : (err.codec_kind == sp::CodecErrorKind::Parse ? "ParseError" : "EncodingError");
            pybind11::object exc = err.has_line
                ? errors.attr(cls_name)(
                    pybind11::arg("line") = err.err_line,
                    pybind11::arg("ip") = err.err_ip,
                    pybind11::arg("msg") = err.err_msg
                )
                : errors.attr(cls_name)(pybind11::arg("msg") = err.err_msg);
            PyErr_SetObject(reinterpret_cast<PyObject*>(Py_TYPE(exc.ptr())), exc.ptr());
        }
    });

    pybind11::class_<spacelang::VM>(module, "VM")
        .def(pybind11::init<pybind11::object>())
        .def("run", &spacelang::VM::run)
        .def(
            "run_sandboxed",
            &spacelang::VM::run_sandboxed,
            pybind11::arg("max_steps") = 50000,
            pybind11::arg("builtin_overrides") = pybind11::none(),
            pybind11::arg("record_calls") = false,
            pybind11::arg("max_power_exp") = 1000,
            pybind11::arg("max_seq_len") = 100000,
            pybind11::arg("max_seconds") = 0.0,
            pybind11::arg("max_int_bits") = 16384,
            pybind11::arg("import_override") = pybind11::none(),
            pybind11::arg("format_validator") = pybind11::none()
        )
        .def(
            "call_function_sandboxed",
            &spacelang::VM::call_function_sandboxed,
            pybind11::arg("func_id"),
            pybind11::arg("args"),
            pybind11::arg("closure_cells") = pybind11::none(),
            pybind11::arg("max_steps") = 50000,
            pybind11::arg("builtin_overrides") = pybind11::none(),
            pybind11::arg("max_power_exp") = 1000,
            pybind11::arg("max_seq_len") = 100000,
            pybind11::arg("max_seconds") = 0.0,
            pybind11::arg("max_int_bits") = 16384,
            pybind11::arg("import_override") = pybind11::none(),
            pybind11::arg("format_validator") = pybind11::none()
        )
        .def_property_readonly("stack", &spacelang::VM::stack)
        .def_property_readonly("globals", &spacelang::VM::globals)
        .def_property_readonly("last_steps", &spacelang::VM::last_steps);

    module.def("assemble_spasm", &py_assemble_spasm, pybind11::arg("src"));
    module.def("decode_sp", &py_decode_sp, pybind11::arg("src"));
    module.def(
        "encode_sp",
        &py_encode_sp,
        pybind11::arg("program"),
        pybind11::arg("include_names") = false,
        pybind11::arg("auto_compress") = false
    );
    module.def(
        "disassemble_spasm",
        &py_disassemble_spasm,
        pybind11::arg("program"),
        pybind11::arg("annotate") = false
    );
    module.def(
        "strip_spasm_annotations",
        [](const std::string& src) { return sp::strip_spasm_annotations(src); },
        pybind11::arg("src")
    );
    module.def(
        "annotate_spasm",
        [](const std::string& src) { return sp::annotate_spasm(src); },
        pybind11::arg("src")
    );
}
