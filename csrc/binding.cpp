#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>

#include "sp_codec_asm.hpp"
#include "vm.hpp"

namespace py = pybind11;

namespace {

inline void throw_fallback(const char* msg) {
    PyErr_Clear();
    throw py::value_error(msg);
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
    py::dict d = py::reinterpret_borrow<py::dict>(names_obj);
    Py_ssize_t pos = 0;
    PyObject* key = nullptr;
    PyObject* val = nullptr;
    while (PyDict_Next(d.ptr(), &pos, &key, &val)) {
        std::string name;
        if (!as_unicode_utf8(key, name)) throw_fallback("invalid name table key");
        std::int64_t id = 0;
        if (PyBool_Check(val) || !as_any_i64(val, id) || id < 0) {
            throw_fallback("invalid name table id");
        }
        if (out.names.contains(name)) throw_fallback("duplicate name table key");
        for (const auto& kv : out.name_order) {
            if (kv.second == id) throw_fallback("duplicate name table id");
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
    while (PyDict_Next(d.ptr(), &pos, &key, &val)) {
        std::string sym;
        if (!as_unicode_utf8(key, sym)) throw_fallback("invalid symbol table key");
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

sp::IrProgram ir_from_py_program(py::handle program, bool need_names, bool need_labels) {
    sp::IrProgram out;
    py::object instrs_obj = py::getattr(program, "instrs");
    if (!PyIter_Check(instrs_obj.ptr()) && !PySequence_Check(instrs_obj.ptr())) {
        throw_fallback("program.instrs is not iterable");
    }
    for (py::handle item : py::reinterpret_borrow<py::iterable>(instrs_obj)) {
        py::object op_obj = py::getattr(item, "op");
        py::object args_obj = py::getattr(item, "args");
        py::object line_obj = py::getattr(item, "line");
        std::int64_t op_v = 0;
        if (!as_any_i64(op_obj, op_v) || op_v < 0 || op_v >= 49) {
            throw_fallback("invalid instruction opcode");
        }
        std::int64_t line_v = 0;
        if (PyBool_Check(line_obj.ptr()) || !as_any_i64(line_obj, line_v)
            || line_v < std::numeric_limits<int>::min()
            || line_v > std::numeric_limits<int>::max()) {
            throw_fallback("invalid instruction line");
        }
        if (!PySequence_Check(args_obj.ptr())) throw_fallback("instruction args must be a sequence");
        py::sequence args_seq = py::reinterpret_borrow<py::sequence>(args_obj);
        const auto op = static_cast<sp::IrOp>(op_v);
        const sp::IrOpcodeMeta& meta = sp::kIrOpcodeTable[static_cast<std::size_t>(op_v)];
        sp::IrInstr ins;
        ins.op = op;
        ins.line = static_cast<int>(line_v);
        if (op == sp::IrOp::PUSH_STR) {
            const Py_ssize_t n = args_seq.size();
            if (n < 1) throw_fallback("PUSH_STR requires a length");
            std::int64_t count = 0;
            if (!as_exact_i64(args_seq[0], count)) throw_fallback("PUSH_STR length must be an integer");
            if (count < 0 || count > static_cast<std::int64_t>(sp::SP_MAX_STRING_CHUNK)) {
                throw_fallback("invalid PUSH_STR length");
            }
            if (n - 1 != count) throw_fallback("PUSH_STR payload length mismatch");
            ins.str_payload.reserve(static_cast<std::size_t>(count));
            for (Py_ssize_t i = 1; i < n; ++i) {
                std::int64_t cp = 0;
                if (!as_exact_i64(args_seq[i], cp)) throw_fallback("PUSH_STR code point must be an integer");
                if (cp < 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
                    throw_fallback("invalid PUSH_STR code point");
                }
                sp::append_utf8_cp(ins.str_payload, static_cast<std::uint32_t>(cp));
            }
        } else {
            const Py_ssize_t n = args_seq.size();
            if (n != static_cast<Py_ssize_t>(meta.arity)) throw_fallback("invalid argument count");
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
                    PyObject* dec_obj = PyObject_Str(arg_obj.ptr());
                    if (dec_obj == nullptr) throw py::error_already_set();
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
                throw_fallback("instruction arguments must be integers");
            }
        }
        out.instrs.push_back(std::move(ins));
    }
    if (need_names) load_symbol_table(program, "names", out, true);
    if (need_labels) load_symbol_table(program, "labels", out, false);
    return out;
}

py::object py_assemble_spasm(const std::string& src) {
    return to_py_program(sp::assemble_spasm(src));
}

py::object py_decode_sp(const std::string& src) {
    return to_py_program(sp::decode_sp(src));
}

std::string py_encode_sp(py::handle program, bool include_names, bool auto_compress) {
    sp::IrProgram ir = ir_from_py_program(program, false, false);
    if (include_names) load_names_for_encode(program, ir);
    return sp::encode_sp(ir, include_names, auto_compress);
}

std::string py_disassemble_spasm(py::handle program, bool annotate) {
    sp::IrProgram ir = ir_from_py_program(program, true, true);
    return sp::disassemble_spasm(ir, annotate);
}

}  // namespace

PYBIND11_MODULE(_spacelang_cpp, module) {
    pybind11::register_exception_translator([](std::exception_ptr ptr) {
        try {
            if (ptr) {
                std::rethrow_exception(ptr);
            }
        } catch (const spacelang::SandboxAbort& abort) {
            const auto errors = pybind11::module_::import("spacelang.errors");
            const auto exc = errors.attr("SandboxAbort")(abort.code, abort.what());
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
