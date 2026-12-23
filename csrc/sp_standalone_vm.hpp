#pragma once

// =============================================================================
// Core Module: csrc/sp_standalone_vm.hpp  (Unified 49-Opcode Standalone/Wasm VM)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - Executes all 49 Core IR opcodes (0..48) iteratively on a heap-backed
//       `CallFrame` stack (zero C++ recursion on SpaceLang function calls).
//     - Shares 100% of value representation (`sp::Value`, `sp::Rc<T>`,
//       `sp::BigInt`, `sp::std_k`) with `native/aot_runtime_standalone.hpp`.
//     - `template <bool Traced>` specializes the hot interpreter loop so
//       `run_program()` pays zero snapshot/JSON serialization overhead while
//       `trace_program()` emits the exact `spacelang/vm_trace.py` JSON schema.
//     - Enforces configurable resource ceilings (`max_steps`, `max_call_depth`,
//       `max_stack_depth`, `max_int_bits`, `max_str_digits`, `max_seq_len`,
//       `max_output_chars`) to keep browser Workers responsive and bounded.
//     - Host I/O (`open()`, `input()`, `sys.argv`) is disabled by default
//       (`VmConfig::allow_host_io == false`) on every platform and only enabled
//       when trusted CLI/self-hosting callers opt in via `VmConfig::cli_trusted()`.
//   Ownership & Boundaries:
//     - Every high-level JSON entry point runs inside `sp::RuntimeGuard`
//       (`break_all_cycles()`), `sp::BigIntLimitsGuard`, and
//       `sp::StdoutCaptureGuard` so cyclic closures/containers never leak.
//     - Unsupported host/Python-only features (`import re`, `import os`,
//       `re.compile`, `os.system`, legacy v0 inputs) surface structured
//       `fallback_reason` strings so `/studio` can transparently fall back.
//   Concurrency & Complexity:
//     - Thread-safe across independent invocations (thread-local runtime state).
//     - O(1) per bytecode step; O(H) per traced step with H <= 256 heap cap.
//   Why Not:
//     - Why reuse `aot_runtime_standalone.hpp` instead of writing a second Wasm
//       runtime? One shared C++20 runtime eliminates semantic drift between
//       native standalone AOT and browser `/studio` and halves maintenance cost.
// =============================================================================

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../native/aot_runtime_standalone.hpp"
#include "sp_codec_asm.hpp"

namespace sp {

// Structured signal for features intentionally delegated to Pyodide in `/studio`
// (e.g. `import re`, `import os`, `re.compile`, `os.system`).
struct UnsupportedFeatureSignal : std::runtime_error {
    std::string reason;
    UnsupportedFeatureSignal(std::string r, const std::string& msg)
        : std::runtime_error(msg), reason(std::move(r)) {}
};

inline constexpr std::uint64_t DEFAULT_RUN_MAX_STEPS = 1'618'033'988ULL;
inline constexpr std::uint64_t DEFAULT_TRACE_MAX_STEPS = 3'141'592ULL;
inline constexpr std::uint64_t DEFAULT_SESSION_RNG_SEED = 0x5A17C0DECAFEBABEULL;
inline constexpr std::uint64_t BACKWARD_PREFETCH_WINDOW = 32ULL;

struct VmConfig {
    std::uint64_t max_steps = DEFAULT_RUN_MAX_STEPS;
    std::size_t max_call_depth = 1000;
    std::size_t max_stack_depth = 16384;
    std::size_t max_int_bits = 1'048'576;
    std::size_t max_str_digits = 4300;
    std::size_t max_seq_len = 2'000'000;
    std::size_t max_output_chars = 512'000;
    bool include_heap = true;
    bool allow_host_io = false;

    // Trusted native CLI / self-hosting configuration: enables host open(),
    // stdin input(), and sys.argv while removing browser-oriented caps.
    static constexpr VmConfig cli_trusted() noexcept {
        VmConfig cfg;
        cfg.max_steps = 0ULL;
        cfg.max_call_depth = 1000;
        cfg.max_stack_depth = 65536;
        cfg.max_int_bits = 0;
        cfg.max_str_digits = 0;
        cfg.max_seq_len = static_cast<std::size_t>(1ULL << 30);
        cfg.max_output_chars = 0;
        cfg.include_heap = false;
        cfg.allow_host_io = true;
        return cfg;
    }
};

struct VmRunResult {
    bool ok = false;
    Value return_value = Value::nil();
    std::string output;
    std::uint64_t steps = 0;
    bool truncated = false;
    std::string error;
    std::string fallback_reason;
};

namespace detail {

inline Value vm_call_method(const Value& recv, const std::string& method, const std::vector<Value>& args, std::size_t max_seq_len);

inline Value vm_bound_method_trampoline(const std::vector<Value>& args, const std::vector<Value>& cells) {
    // cells[0] = receiver, cells[1] = method name str, cells[2] = active VmConfig::max_seq_len
    const std::size_t limit = cells.size() >= 3
        ? static_cast<std::size_t>(as_i64(cells[2]))
        : 2'000'000;
    return vm_call_method(cells[0], as_str(cells[1]).text, args, limit);
}

inline Value make_bound_method(const Value& recv, std::string method, std::size_t max_seq_len = 2'000'000) {
    auto obj = make_rc<FuncObj>();
    obj->fn = &vm_bound_method_trampoline;
    obj->variadic_builtin = true;
    obj->cells.push_back(recv);
    obj->cells.push_back(make_str(std::move(method)));
    obj->cells.push_back(Value::from_int(static_cast<std::int64_t>(max_seq_len)));
    return Value::from_obj(Tag::Func, std::move(obj));
}

inline bool is_known_method_for_tag(Tag tag, std::string_view m) noexcept {
    switch (tag) {
        case Tag::List:
            return m == "append" || m == "pop" || m == "extend" || m == "insert" || m == "clear"
                || m == "copy" || m == "reverse" || m == "count" || m == "index" || m == "sort"
                || m == "remove";
        case Tag::Tuple:
            return m == "count" || m == "index";
        case Tag::Str:
            return m == "find" || m == "rfind" || m == "index" || m == "rindex"
                || m == "startswith" || m == "endswith" || m == "upper" || m == "lower"
                || m == "strip" || m == "lstrip" || m == "rstrip" || m == "split" || m == "rsplit"
                || m == "splitlines" || m == "join" || m == "replace" || m == "count"
                || m == "isdigit" || m == "isalpha" || m == "isalnum" || m == "isspace"
                || m == "isupper" || m == "islower" || m == "capitalize" || m == "title"
                || m == "zfill" || m == "format";
        case Tag::Dict:
            return m == "get" || m == "keys" || m == "values" || m == "items" || m == "pop"
                || m == "setdefault" || m == "update" || m == "clear" || m == "copy";
        case Tag::Set:
            return m == "add" || m == "discard" || m == "remove" || m == "pop" || m == "clear"
                || m == "copy" || m == "update" || m == "union" || m == "intersection"
                || m == "difference" || m == "symmetric_difference" || m == "issubset"
                || m == "issuperset" || m == "isdisjoint";
        case Tag::Int:
        case Tag::Bool:
        case Tag::BigInt:
            return m == "bit_length" || m == "bit_count";
        case Tag::IntArray:
        case Tag::FloatArray:
        case Tag::ByteBuffer:
            return m == "append" || m == "extend" || m == "pop" || m == "clear"
                || m == "resize" || m == "copy" || m == "fill" || m == "sort" || m == "to_list";
        case Tag::IntView:
        case Tag::FloatView:
        case Tag::ByteView:
            return m == "fill" || m == "sort" || m == "to_list";
        case Tag::FastRng:
            return m == "reseed" || m == "next_u64" || m == "next_f64" || m == "randint";
        case Tag::File:
            return m == "close" || m == "write" || m == "read" || m == "readline";
        default:
            return false;
    }
}

inline Value vm_get_attr(const Value& recv, const std::string& attr, std::size_t max_seq_len = 2'000'000) {
    if (recv.tag == Tag::Module) {
        const std::string& m = as_module(recv).name;
        if (m == "math") {
            if (attr == "pi") return Value::from_float(3.14159265358979323846);
            if (attr == "e") return Value::from_float(2.71828182845904523536);
            if (attr == "inf") return Value::from_float(std::numeric_limits<double>::infinity());
            if (attr == "nan") return Value::from_float(std::numeric_limits<double>::quiet_NaN());
            if (attr == "tau") return Value::from_float(6.28318530717958647692);
            if (attr == "sqrt" || attr == "sin" || attr == "cos" || attr == "tan"
                || attr == "floor" || attr == "ceil" || attr == "fabs" || attr == "exp"
                || attr == "log" || attr == "gcd" || attr == "isqrt" || attr == "isnan"
                || attr == "isinf" || attr == "isfinite" || attr == "pow" || attr == "atan2"
                || attr == "asin" || attr == "acos" || attr == "atan" || attr == "factorial") {
                return make_variadic_builtin(&math_callable_trampoline, attr);
            }
            throw Error(ErrorKind::AttributeError, "module 'math' has no attribute '" + attr + "'");
        }
        if (m == "random") {
            if (attr == "seed" || attr == "random" || attr == "uniform" || attr == "randint"
                || attr == "randrange" || attr == "choice" || attr == "shuffle") {
                return make_variadic_builtin(&random_callable_trampoline, attr);
            }
            throw Error(ErrorKind::AttributeError, "module 'random' has no attribute '" + attr + "'");
        }
        if (m == "sys") {
            if (attr == "exit") return make_variadic_builtin(&sys_callable_trampoline, attr);
            throw Error(ErrorKind::AttributeError, "module 'sys' has no attribute '" + attr + "'");
        }
        if (m == "spacelang.std") {
            if (attr == "hints") return make_module("spacelang.std.hints");
            if (attr == "USING_NATIVE") return Value::from_bool(true);
            if (attr == "IntArray" || attr == "FloatArray" || attr == "ByteBuffer"
                || attr == "FastRng" || attr == "view" || attr == "sum" || attr == "dot"
                || attr == "min" || attr == "max" || attr == "argmin" || attr == "argmax"
                || attr == "sort" || attr == "lower_bound" || attr == "prefix_sum" || attr == "fill"
                || attr == "popcount" || attr == "clz" || attr == "ctz" || attr == "rotl64"
                || attr == "rotr64" || attr == "gcd" || attr == "isqrt" || attr == "powmod"
                || attr == "is_prime") {
                return make_variadic_builtin(&std_callable_trampoline, attr);
            }
            throw Error(ErrorKind::AttributeError, "module 'spacelang.std' has no attribute '" + attr + "'");
        }
        if (m == "spacelang.std.hints") {
            if (attr == "likely" || attr == "unlikely" || attr == "unroll") {
                return make_variadic_builtin(&std_hints_trampoline, attr);
            }
            throw Error(ErrorKind::AttributeError, "module 'spacelang.std.hints' has no attribute '" + attr + "'");
        }
    }
    if (recv.tag == Tag::Range) {
        const auto& r = as_range(recv);
        if (attr == "start") return Value::from_int(r.start);
        if (attr == "stop") return Value::from_int(r.stop);
        if (attr == "step") return Value::from_int(r.step);
    }
    if (recv.tag == Tag::Slice) {
        const auto& sl = as_slice(recv);
        if (attr == "start") return sl.has_start ? Value::from_int(sl.start) : Value::nil();
        if (attr == "stop") return sl.has_stop ? Value::from_int(sl.stop) : Value::nil();
        if (attr == "step") return sl.has_step ? Value::from_int(sl.step) : Value::nil();
    }
    if (is_known_method_for_tag(recv.tag, attr)) {
        return make_bound_method(recv, attr, max_seq_len);
    }
    throw Error(ErrorKind::AttributeError, "object has no attribute '" + attr + "'");
}

inline Value vm_call_method(const Value& recv, const std::string& method, const std::vector<Value>& args, std::size_t max_seq_len) {
    // Extended methods beyond `aot_runtime_standalone.hpp` for full Python/VM parity.
    if (recv.tag == Tag::Int || recv.tag == Tag::Bool || recv.tag == Tag::BigInt) {
        const BigInt bi = as_bigint_val(recv);
        if (method == "bit_length") {
            if (!args.empty()) throw Error(ErrorKind::TypeError, "bit_length() takes no arguments");
            return Value::from_int(static_cast<std::int64_t>(bi.bit_length()));
        }
        if (method == "bit_count") {
            if (!args.empty()) throw Error(ErrorKind::TypeError, "bit_count() takes no arguments");
            return Value::from_int(static_cast<std::int64_t>(bi.abs().popcount_nonneg()));
        }
        throw Error(ErrorKind::AttributeError, "'int' object has no attribute '" + method + "'");
    }
    if (recv.tag == Tag::Tuple) {
        const auto& items = as_tuple(recv).items;
        if (method == "count") {
            if (args.size() != 1) throw Error(ErrorKind::TypeError, "tuple.count() takes exactly 1 argument");
            std::int64_t n = 0;
            for (const auto& x : items) if (values_equal(x, args[0], 1)) ++n;
            return Value::from_int(n);
        }
        if (method == "index") {
            if (args.empty()) throw Error(ErrorKind::TypeError, "tuple.index() takes at least 1 argument");
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (values_equal(items[i], args[0], 1)) return Value::from_int(static_cast<std::int64_t>(i));
            }
            throw Error(ErrorKind::ValueError, "tuple.index(x): x not in tuple");
        }
        throw Error(ErrorKind::AttributeError, "'tuple' object has no attribute '" + method + "'");
    }
    if (recv.tag == Tag::List) {
        auto& items = as_list(recv).items;
        if (method == "remove") {
            if (args.size() != 1) throw Error(ErrorKind::TypeError, "list.remove() takes exactly 1 argument");
            for (auto it = items.begin(); it != items.end(); ++it) {
                if (values_equal(*it, args[0], 1)) {
                    items.erase(it);
                    return Value::nil();
                }
            }
            throw Error(ErrorKind::ValueError, "list.remove(x): x not in list");
        }
        if (method == "append" && items.size() >= max_seq_len) {
            throw Error(ErrorKind::MemoryError, "resource_limit: list length exceeds limit");
        }
        if (method == "insert") {
            if (args.size() != 2) throw Error(ErrorKind::TypeError, "list.insert() takes 2 arguments");
            if (items.size() >= max_seq_len) {
                throw Error(ErrorKind::MemoryError, "resource_limit: list length exceeds limit");
            }
        }
        if (method == "extend") {
            if (args.size() != 1) throw Error(ErrorKind::TypeError, "list.extend() takes 1 argument");
            list_extend(recv, args[0], max_seq_len);
            return Value::nil();
        }
    }
    if (recv.tag == Tag::Dict) {
        auto& d = as_dict(recv);
        if (method == "setdefault") {
            if (args.empty() || args.size() > 2) throw Error(ErrorKind::TypeError, "dict.setdefault() takes 1 or 2 arguments");
            Value* found = dict_find(d, args[0]);
            if (found != nullptr) return *found;
            Value def = args.size() == 2 ? args[1] : Value::nil();
            if (d.items.size() >= max_seq_len) throw Error(ErrorKind::MemoryError, "resource_limit: dict size exceeds limit");
            dict_set(d, args[0], def);
            return def;
        }
        if (method == "update") {
            if (args.size() > 1) throw Error(ErrorKind::TypeError, "dict.update() takes at most 1 argument");
            if (args.size() == 1) dict_update(recv, args[0], false, max_seq_len);
            return Value::nil();
        }
    }
    if (recv.tag == Tag::Set) {
        auto& s = as_set(recv);
        if (method == "add") {
            if (args.size() != 1) throw Error(ErrorKind::TypeError, "set.add() takes 1 argument");
            if (!set_contains(s, args[0]) && s.items.size() >= max_seq_len) {
                throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
            }
            set_add(s, args[0]);
            return Value::nil();
        }
        if (method == "pop") {
            if (!args.empty()) throw Error(ErrorKind::TypeError, "set.pop() takes no arguments");
            if (s.items.empty()) throw Error(ErrorKind::KeyError, "pop from an empty set");
            Value out = std::move(s.items.back());
            s.items.pop_back();
            return out;
        }
        if (method == "update") {
            for (const auto& arg : args) {
                Value it = get_iter(arg);
                Value item;
                while (iter_next(it, item)) {
                    if (!set_contains(s, item) && s.items.size() >= max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    set_add(s, item);
                }
            }
            return Value::nil();
        }
        if (method == "union") {
            Value res = make_set();
            auto& out = as_set(res);
            out.items = s.items;
            for (const auto& arg : args) {
                Value it = get_iter(arg);
                Value item;
                while (iter_next(it, item)) {
                    if (!set_contains(out, item) && out.items.size() >= max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    set_add(out, item);
                }
            }
            return res;
        }
        if (method == "intersection") {
            Value res = make_set();
            auto& out = as_set(res);
            out.items = s.items;
            for (const auto& arg : args) {
                Value rhs_set = make_set();
                Value it = get_iter(arg);
                Value item;
                while (iter_next(it, item)) {
                    if (!set_contains(as_set(rhs_set), item) && as_set(rhs_set).items.size() >= max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    set_add(as_set(rhs_set), item);
                }
                std::vector<Value> kept;
                for (const auto& x : out.items) {
                    if (set_contains(as_set(rhs_set), x)) kept.push_back(x);
                }
                out.items.swap(kept);
            }
            return res;
        }
        if (method == "difference") {
            Value res = make_set();
            auto& out = as_set(res);
            out.items = s.items;
            for (const auto& arg : args) {
                Value rhs_set = make_set();
                Value it = get_iter(arg);
                Value item;
                while (iter_next(it, item)) {
                    if (!set_contains(as_set(rhs_set), item) && as_set(rhs_set).items.size() >= max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    set_add(as_set(rhs_set), item);
                }
                std::vector<Value> kept;
                for (const auto& x : out.items) {
                    if (!set_contains(as_set(rhs_set), x)) kept.push_back(x);
                }
                out.items.swap(kept);
            }
            return res;
        }
        if (method == "symmetric_difference") {
            if (args.size() != 1) throw Error(ErrorKind::TypeError, "symmetric_difference() takes exactly 1 argument");
            Value rhs_set = make_set();
            Value it = get_iter(args[0]);
            Value item;
            while (iter_next(it, item)) {
                if (!set_contains(as_set(rhs_set), item) && as_set(rhs_set).items.size() >= max_seq_len) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                }
                set_add(as_set(rhs_set), item);
            }
            Value res = make_set();
            auto& out = as_set(res);
            for (const auto& x : s.items) {
                if (!set_contains(as_set(rhs_set), x)) {
                    if (out.items.size() >= max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    set_add(out, x);
                }
            }
            for (const auto& x : as_set(rhs_set).items) {
                if (!set_contains(s, x)) {
                    if (out.items.size() >= max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    set_add(out, x);
                }
            }
            return res;
        }
        if (method == "issubset" || method == "issuperset" || method == "isdisjoint") {
            if (args.size() != 1) throw Error(ErrorKind::TypeError, method + "() takes exactly 1 argument");
            Value owned_rhs;
            const SetObj* rhs_ptr = nullptr;
            if (args[0].tag == Tag::Set) {
                rhs_ptr = &as_set(args[0]);
                if (rhs_ptr->items.size() > max_seq_len) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: set operation exceeds limit");
                }
            } else {
                owned_rhs = make_set();
                auto& rhs_obj = as_set(owned_rhs);
                Value it = get_iter(args[0]);
                Value item;
                std::size_t seen = 0;
                while (iter_next(it, item)) {
                    if (seen >= max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set operation exceeds limit");
                    }
                    ++seen;
                    if (!set_contains(rhs_obj, item) && rhs_obj.items.size() >= max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    set_add(rhs_obj, item);
                }
                rhs_ptr = &rhs_obj;
            }
            const SetObj& rhs = *rhs_ptr;
            if (method == "issubset") {
                for (const auto& x : s.items) if (!set_contains(rhs, x)) return Value::from_bool(false);
                return Value::from_bool(true);
            }
            if (method == "issuperset") {
                for (const auto& x : rhs.items) if (!set_contains(s, x)) return Value::from_bool(false);
                return Value::from_bool(true);
            }
            for (const auto& x : s.items) if (set_contains(rhs, x)) return Value::from_bool(false);
            return Value::from_bool(true);
        }
    }
    if (recv.tag == Tag::Str) {
        const std::string& text = as_str(recv).text;
        if (method == "isdigit" || method == "isalpha" || method == "isalnum"
            || method == "isspace" || method == "isupper" || method == "islower") {
            if (!args.empty()) throw Error(ErrorKind::TypeError, method + "() takes no arguments");
            if (text.empty()) return Value::from_bool(false);
            bool any_cased = false;
            for (unsigned char ch : text) {
                if (method == "isdigit" && !std::isdigit(ch)) return Value::from_bool(false);
                if (method == "isalpha" && !std::isalpha(ch)) return Value::from_bool(false);
                if (method == "isalnum" && !std::isalnum(ch)) return Value::from_bool(false);
                if (method == "isspace" && !std::isspace(ch)) return Value::from_bool(false);
                if (method == "isupper") {
                    if (std::islower(ch)) return Value::from_bool(false);
                    if (std::isupper(ch)) any_cased = true;
                }
                if (method == "islower") {
                    if (std::isupper(ch)) return Value::from_bool(false);
                    if (std::islower(ch)) any_cased = true;
                }
            }
            if (method == "isupper" || method == "islower") return Value::from_bool(any_cased);
            return Value::from_bool(true);
        }
        if (method == "rfind") {
            if (args.empty() || args[0].tag != Tag::Str) throw Error(ErrorKind::TypeError, "str.rfind() requires str");
            const std::string& sub = as_str(args[0]).text;
            const auto cp_len = static_cast<std::int64_t>(utf8_codepoint_len(text));
            std::int64_t start_cp = args.size() >= 2 ? as_i64(args[1]) : 0;
            std::int64_t end_cp = args.size() >= 3 ? as_i64(args[2]) : cp_len;
            if (start_cp < 0) start_cp = std::max<std::int64_t>(0, start_cp + cp_len);
            if (end_cp < 0) end_cp = std::max<std::int64_t>(0, end_cp + cp_len);
            start_cp = std::min(start_cp, cp_len);
            end_cp = std::min(end_cp, cp_len);
            if (start_cp > end_cp) return Value::from_int(-1);
            const std::size_t start_b = utf8_cp_to_byte(text, static_cast<std::size_t>(start_cp));
            const std::size_t end_b = utf8_cp_to_byte(text, static_cast<std::size_t>(end_cp));
            if (sub.size() > end_b - start_b) return Value::from_int(-1);
            const std::size_t found = text.rfind(sub, end_b - sub.size());
            if (found == std::string::npos || found < start_b) return Value::from_int(-1);
            return Value::from_int(static_cast<std::int64_t>(utf8_byte_to_cp(text, found)));
        }
        if (method == "index" || method == "rindex") {
            const Value pos = (method == "index") ? call_method(recv, "find", args) : vm_call_method(recv, "rfind", args, max_seq_len);
            if (pos.num.i < 0) throw Error(ErrorKind::ValueError, "substring not found");
            return pos;
        }
        if (method == "splitlines") {
            const bool keepends = !args.empty() && truthy(args[0]);
            std::vector<Value> lines;
            std::size_t i = 0;
            while (i < text.size()) {
                std::size_t start = i;
                while (i < text.size() && text[i] != '\n' && text[i] != '\r') ++i;
                std::size_t end = i;
                if (i < text.size()) {
                    if (text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n') i += 2;
                    else ++i;
                }
                lines.push_back(make_str(text.substr(start, (keepends ? i : end) - start)));
            }
            return make_list(std::move(lines));
        }
        if (method == "zfill") {
            if (args.size() != 1) throw Error(ErrorKind::TypeError, "str.zfill() takes 1 argument");
            if (args[0].tag == Tag::BigInt) {
                if (as_bigint(args[0]).is_negative()) return recv;
                throw Error(ErrorKind::MemoryError, "resource_limit: string length exceeds limit");
            }
            const std::int64_t width = as_i64(args[0]);
            const std::uint64_t cp_len = static_cast<std::uint64_t>(utf8_codepoint_len(text));
            if (width <= 0 || static_cast<std::uint64_t>(width) <= cp_len) return recv;
            const std::uint64_t pad64 = static_cast<std::uint64_t>(width) - cp_len;
            if (text.size() > max_seq_len
                || pad64 > static_cast<std::uint64_t>(max_seq_len - text.size())) {
                throw Error(ErrorKind::MemoryError, "resource_limit: string length exceeds limit");
            }
            const std::size_t pad = static_cast<std::size_t>(pad64);
            if (!text.empty() && (text[0] == '+' || text[0] == '-')) {
                return make_str(std::string(1, text[0]) + std::string(pad, '0') + text.substr(1));
            }
            return make_str(std::string(pad, '0') + text);
        }
        if (method == "capitalize") {
            std::string out = text;
            for (std::size_t i = 0; i < out.size(); ++i) {
                const auto uc = static_cast<unsigned char>(out[i]);
                out[i] = static_cast<char>(i == 0 ? std::toupper(uc) : std::tolower(uc));
            }
            return make_str(std::move(out));
        }
        if (method == "title") {
            std::string out = text;
            bool in_word = false;
            for (char& ch : out) {
                const auto uc = static_cast<unsigned char>(ch);
                if (std::isalpha(uc)) {
                    ch = static_cast<char>(in_word ? std::tolower(uc) : std::toupper(uc));
                    in_word = true;
                } else {
                    in_word = false;
                }
            }
            return make_str(std::move(out));
        }
        if (method == "format") {
            std::string out;
            out.reserve(text.size());
            std::size_t auto_index = 0;
            bool used_auto = false;
            bool used_manual = false;
            auto append_checked = [&](std::string_view piece) {
                if (piece.size() > max_seq_len || out.size() > max_seq_len - piece.size()) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: string length exceeds limit");
                }
                out.append(piece.data(), piece.size());
            };
            const std::size_t n = text.size();
            for (std::size_t i = 0; i < n;) {
                if (text[i] == '{') {
                    if (i + 1 < n && text[i + 1] == '{') {
                        append_checked("{");
                        i += 2;
                        continue;
                    }
                    const std::size_t close = text.find('}', i + 1);
                    if (close == std::string::npos) {
                        throw Error(ErrorKind::ValueError, "bad format() replacement field");
                    }
                    const std::string_view spec(text.data() + i + 1, close - (i + 1));
                    std::string_view idx_part = spec;
                    bool repr_mode = false;
                    const std::size_t bang = spec.find('!');
                    if (bang != std::string_view::npos) {
                        idx_part = spec.substr(0, bang);
                        const std::string_view conv = spec.substr(bang + 1);
                        if (conv == "r") {
                            repr_mode = true;
                        } else if (conv == "s") {
                            repr_mode = false;
                        } else {
                            throw Error(ErrorKind::ValueError, "bad format() replacement field");
                        }
                    }
                    std::size_t arg_idx = 0;
                    if (idx_part.empty()) {
                        if (used_manual) {
                            throw Error(ErrorKind::ValueError, "bad format() replacement field");
                        }
                        used_auto = true;
                        arg_idx = auto_index++;
                    } else {
                        if (used_auto) {
                            throw Error(ErrorKind::ValueError, "bad format() replacement field");
                        }
                        used_manual = true;
                        for (char ch : idx_part) {
                            if (!std::isdigit(static_cast<unsigned char>(ch))) {
                                throw Error(ErrorKind::ValueError, "bad format() replacement field");
                            }
                            if (arg_idx > (std::numeric_limits<std::size_t>::max() - 9u) / 10u) {
                                throw Error(ErrorKind::IndexError, "not enough arguments for format()");
                            }
                            arg_idx = arg_idx * 10u + static_cast<std::size_t>(ch - '0');
                        }
                    }
                    if (arg_idx >= args.size()) {
                        throw Error(ErrorKind::IndexError, "not enough arguments for format()");
                    }
                    const std::string piece = format_value(args[arg_idx], repr_mode);
                    append_checked(piece);
                    i = close + 1;
                } else if (text[i] == '}') {
                    if (i + 1 < n && text[i + 1] == '}') {
                        append_checked("}");
                        i += 2;
                        continue;
                    }
                    throw Error(ErrorKind::ValueError, "bad format() replacement field");
                } else {
                    append_checked(std::string_view(&text[i], 1));
                    ++i;
                }
            }
            return make_str(std::move(out));
        }
    }
    if (recv.tag == Tag::Module && as_module(recv).name == "spacelang.std") {
        if ((method == "IntArray" || method == "FloatArray" || method == "ByteBuffer")
            && !args.empty() && args[0].tag == Tag::Int
            && args[0].num.i > 0
            && static_cast<std::uint64_t>(args[0].num.i) > static_cast<std::uint64_t>(max_seq_len)) {
            throw Error(ErrorKind::MemoryError, "resource_limit: typed array length exceeds limit");
        }
    }
    if ((recv.tag == Tag::IntArray || recv.tag == Tag::FloatArray || recv.tag == Tag::ByteBuffer)
        && method == "resize" && !args.empty() && args[0].tag == Tag::Int
        && args[0].num.i > 0
        && static_cast<std::uint64_t>(args[0].num.i) > static_cast<std::uint64_t>(max_seq_len)) {
        throw Error(ErrorKind::MemoryError, "resource_limit: typed array resize exceeds limit");
    }
    return call_method(recv, method, args, max_seq_len);
}

inline const char* trace_type_name(const Value& v) noexcept {
    switch (v.tag) {
        case Tag::Nil: return "NoneType";
        case Tag::Bool: return "bool";
        case Tag::Int:
        case Tag::BigInt: return "int";
        case Tag::Float: return "float";
        case Tag::Str: return "str";
        case Tag::List: return "list";
        case Tag::Tuple: return "tuple";
        case Tag::Dict: return "dict";
        case Tag::Set: return "set";
        case Tag::Range: return "range";
        case Tag::Slice: return "slice";
        case Tag::Iter: return "iterator";
        case Tag::Cell: return "Cell";
        case Tag::File: return "TextIOWrapper";
        case Tag::Module: return "module";
        case Tag::Func: return as_func(v).variadic_builtin ? "builtin_function_or_method" : "Closure";
        case Tag::IntArray: return "IntArray";
        case Tag::FloatArray: return "FloatArray";
        case Tag::ByteBuffer: return "ByteBuffer";
        case Tag::IntView: return "IntView";
        case Tag::FloatView: return "FloatView";
        case Tag::ByteView: return "ByteView";
        case Tag::FastRng: return "FastRng";
    }
    return "object";
}

inline bool is_trace_heap_object(const Value& v) noexcept {
    switch (v.tag) {
        case Tag::List:
        case Tag::Tuple:
        case Tag::Dict:
        case Tag::Set:
        case Tag::Cell:
        case Tag::IntArray:
        case Tag::FloatArray:
        case Tag::ByteBuffer:
        case Tag::IntView:
        case Tag::FloatView:
        case Tag::ByteView:
        case Tag::FastRng:
            return true;
        case Tag::Func:
            return !as_func(v).variadic_builtin;
        default:
            return false;
    }
}

struct CanonicalRefMap {
    std::unordered_map<const void*, std::string> ids;
    std::uint64_t next_id = 1;

    const std::string& id_for(const Value& v) {
        const void* ptr = v.num.obj;
        auto it = ids.find(ptr);
        if (it != ids.end()) return it->second;
        auto [ins_it, _] = ids.emplace(ptr, std::to_string(next_id++));
        return ins_it->second;
    }
};

inline std::string truncate_trace_str(const std::string& s, std::size_t max_bytes = 200) {
    if (s.size() <= max_bytes) return s;
    const std::size_t half = (max_bytes > 5) ? (max_bytes - 3) / 2 : 1;
    return s.substr(0, half) + "..." + s.substr(s.size() - half);
}

inline std::string trace_repr_impl(const Value& v, int level, std::unordered_set<const void*>& active) {
    constexpr std::size_t kMaxElems = 20;
    switch (v.tag) {
        case Tag::Nil: return "None";
        case Tag::Bool: return v.num.b ? "True" : "False";
        case Tag::Int: return std::to_string(v.num.i);
        case Tag::BigInt: return truncate_trace_str(as_bigint(v).to_decimal_str(), 200);
        case Tag::Float: return format_double(v.num.f);
        case Tag::Str: return truncate_trace_str(repr_string(as_str(v).text), 200);
        case Tag::Range: return format_value(v, true);
        case Tag::Slice: {
            const auto& sl = as_slice(v);
            return "slice(" + (sl.has_start ? std::to_string(sl.start) : "None") + ", "
                 + (sl.has_stop ? std::to_string(sl.stop) : "None") + ", "
                 + (sl.has_step ? std::to_string(sl.step) : "None") + ")";
        }
        case Tag::Iter: return "<iterator>";
        case Tag::Module: return "<module '" + as_module(v).name + "'>";
        case Tag::File: return "<file>";
        case Tag::Cell: return "<Cell>";
        case Tag::Func: {
            const auto& fn = as_func(v);
            if (fn.variadic_builtin) return "<built-in function>";
            return "<Closure func_" + std::to_string(fn.vm_func_id) + ">";
        }
        case Tag::FastRng: return "<FastRng>";
        case Tag::List:
        case Tag::Tuple: {
            const bool is_list = (v.tag == Tag::List);
            if (level <= 0 || active.contains(v.num.obj)) return is_list ? "[...]" : "(...)";
            active.insert(v.num.obj);
            const auto& items = is_list ? as_list(v).items : as_tuple(v).items;
            std::string out = is_list ? "[" : "(";
            const std::size_t limit = std::min(items.size(), kMaxElems);
            for (std::size_t i = 0; i < limit; ++i) {
                if (i > 0) out += ", ";
                out += trace_repr_impl(items[i], level - 1, active);
            }
            if (items.size() > kMaxElems) out += ", ...";
            if (!is_list && items.size() == 1) out += ",";
            out += is_list ? "]" : ")";
            active.erase(v.num.obj);
            return truncate_trace_str(out, 200);
        }
        case Tag::Dict: {
            if (level <= 0 || active.contains(v.num.obj)) return "{...}";
            active.insert(v.num.obj);
            const auto& items = as_dict(v).items;
            std::string out = "{";
            const std::size_t limit = std::min(items.size(), kMaxElems);
            for (std::size_t i = 0; i < limit; ++i) {
                if (i > 0) out += ", ";
                out += trace_repr_impl(items[i].first, level - 1, active);
                out += ": ";
                out += trace_repr_impl(items[i].second, level - 1, active);
            }
            if (items.size() > kMaxElems) out += ", ...";
            out += "}";
            active.erase(v.num.obj);
            return truncate_trace_str(out, 200);
        }
        case Tag::Set: {
            const auto& items = as_set(v).items;
            if (items.empty()) return "set()";
            if (level <= 0 || active.contains(v.num.obj)) return "{...}";
            active.insert(v.num.obj);
            std::string out = "{";
            const std::size_t limit = std::min(items.size(), kMaxElems);
            for (std::size_t i = 0; i < limit; ++i) {
                if (i > 0) out += ", ";
                out += trace_repr_impl(items[i], level - 1, active);
            }
            if (items.size() > kMaxElems) out += ", ...";
            out += "}";
            active.erase(v.num.obj);
            return truncate_trace_str(out, 200);
        }
        case Tag::IntArray:
        case Tag::IntView: {
            std::int64_t* p = nullptr; std::size_t n = 0;
            std_slice<std::int64_t>(v, p, n);
            std::string out = std::string(trace_type_name(v)) + "([";
            const std::size_t limit = std::min(n, kMaxElems);
            for (std::size_t i = 0; i < limit; ++i) {
                if (i > 0) out += ", ";
                out += std::to_string(p[i]);
            }
            if (n > kMaxElems) out += ", ...";
            out += "])";
            return truncate_trace_str(out, 200);
        }
        case Tag::FloatArray:
        case Tag::FloatView: {
            double* p = nullptr; std::size_t n = 0;
            std_slice<double>(v, p, n);
            std::string out = std::string(trace_type_name(v)) + "([";
            const std::size_t limit = std::min(n, kMaxElems);
            for (std::size_t i = 0; i < limit; ++i) {
                if (i > 0) out += ", ";
                out += format_double(p[i]);
            }
            if (n > kMaxElems) out += ", ...";
            out += "])";
            return truncate_trace_str(out, 200);
        }
        case Tag::ByteBuffer:
        case Tag::ByteView: {
            std::uint8_t* p = nullptr; std::size_t n = 0;
            std_slice<std::uint8_t>(v, p, n);
            std::string out = std::string(trace_type_name(v)) + "([";
            const std::size_t limit = std::min(n, kMaxElems);
            for (std::size_t i = 0; i < limit; ++i) {
                if (i > 0) out += ", ";
                out += std::to_string(static_cast<unsigned>(p[i]));
            }
            if (n > kMaxElems) out += ", ...";
            out += "])";
            return truncate_trace_str(out, 200);
        }
    }
    return "<object>";
}

inline std::string trace_repr(const Value& v) {
    std::unordered_set<const void*> active;
    return trace_repr_impl(v, 4, active);
}

inline void trace_children(const Value& v, std::vector<Value>& out) {
    switch (v.tag) {
        case Tag::List:
            for (const auto& x : as_list(v).items) out.push_back(x);
            break;
        case Tag::Tuple:
            for (const auto& x : as_tuple(v).items) out.push_back(x);
            break;
        case Tag::Dict:
            for (const auto& kv : as_dict(v).items) {
                out.push_back(kv.first);
                out.push_back(kv.second);
            }
            break;
        case Tag::Set:
            for (const auto& x : as_set(v).items) out.push_back(x);
            break;
        case Tag::Cell:
            if (as_cell(v).initialized) out.push_back(as_cell(v).value);
            break;
        case Tag::Func: {
            const auto& fn = as_func(v);
            if (!fn.variadic_builtin) {
                for (const auto& c : fn.cells) out.push_back(c);
                for (const auto& d : fn.defaults) out.push_back(d.second);
            }
            break;
        }
        default:
            break;
    }
}

inline void write_trace_value_json(JsonWriter& jw, const Value& v, CanonicalRefMap& refs) {
    jw.raw("{\"type\":");
    jw.str_val(trace_type_name(v));
    jw.raw(",\"repr\":");
    jw.str_val(trace_repr(v));
    jw.raw(",\"ref\":");
    if (is_trace_heap_object(v)) {
        jw.str_val(refs.id_for(v));
    } else {
        jw.null_val();
    }
    jw.ch('}');
}

}  // namespace detail

class StandaloneVM {
public:
    struct CallFrame {
        std::int64_t func_id = 0;
        std::size_t return_ip = 0;
        std::vector<Value> locals;
        std::vector<bool> initialized;
        std::vector<Value> closure_cells;
        std::size_t stack_depth = 0;
    };

    enum class TryStage : std::uint8_t { Body = 0, Catch = 1, Finally = 2 };

    struct TryFrame {
        std::size_t catch_ip = 0;
        std::size_t finally_ip = 0;
        std::size_t end_ip = 0;
        TryStage stage = TryStage::Body;
        bool has_exc = false;
        ErrorKind exc_kind = ErrorKind::RuntimeError;
        std::string exc_msg;
        std::size_t call_depth = 0;
        std::size_t stack_depth = 0;
    };

    const IrProgram& program;
    VmConfig config;
    std::vector<Value> stack;
    std::vector<std::pair<std::string, Value>> globals_list;
    std::unordered_map<std::string, std::size_t> globals_index;
    std::vector<CallFrame> call_stack;
    std::vector<TryFrame> try_stack;
    std::size_t ip = 0;
    std::uint64_t steps = 0;
    bool truncated = false;
    Value return_value = Value::nil();
    Value sys_argv = Value::nil();
    std::string* output_buf = nullptr;

    // Trace JSON accumulation buffer (only populated when Traced == true).
    JsonWriter trace_jw;
    std::size_t trace_count = 0;

    StandaloneVM(const IrProgram& prog, VmConfig cfg = {})
        : program(prog), config(cfg), trace_jw(0) {
        stack.reserve(256);
        call_stack.reserve(64);
    }

    // Bind CLI script path and arguments to `__file__`, `__argv__`, and `sys.argv`.
    void set_program_arguments(const std::string& path, const std::vector<std::string>& arguments) {
        std::vector<Value> argv;
        argv.reserve(arguments.size() + 1);
        argv.push_back(make_str(path));
        for (const std::string& arg : arguments) {
            argv.push_back(make_str(arg));
        }
        Value argv_list = make_list(std::move(argv));
        set_global("__file__", make_str(path));
        set_global("__argv__", argv_list);
        sys_argv = std::move(argv_list);
    }

    bool global_is_nonzero(const std::string& name) const {
        const Value* found = get_global(name);
        return found != nullptr && truthy(*found);
    }

    enum class StepStatus : std::uint8_t {
        Continue = 0,
        Halted = 1,
        UncaughtError = 2,
        EndOfProgram = 3,
    };

    bool halted_state = false;
    std::string uncaught_error;

    StepStatus step_one(std::uint64_t step_num, std::string* out_buf, JsonWriter* emit_jw) {
        output_buf = out_buf;
        if (halted_state || ip >= program.instrs.size()) {
            return StepStatus::EndOfProgram;
        }
        ++steps;
        const std::size_t exec_ip = ip;
        const IrInstr& ins = program.instrs[exec_ip];
        try {
            const bool did_halt = execute_one_opcode(exec_ip, ins);
            if (emit_jw != nullptr) {
                write_step_json(*emit_jw, step_num, exec_ip, ins, nullptr);
            }
            if (did_halt) {
                halted_state = true;
                return StepStatus::Halted;
            }
            return StepStatus::Continue;
        } catch (const ExitSignal& sig) {
            return_value = Value::from_int(sig.code);
            if (emit_jw != nullptr) {
                write_step_json(*emit_jw, step_num, exec_ip, ins, nullptr);
            }
            halted_state = true;
            return StepStatus::Halted;
        } catch (const Error& err) {
            if (emit_jw != nullptr) {
                write_step_json(*emit_jw, step_num, exec_ip, ins, &err);
            }
            if (try_stack.empty()) {
                uncaught_error = err.what();
                halted_state = true;
                return StepStatus::UncaughtError;
            }
            raise_error(err.kind, err.what());
            return StepStatus::Continue;
        }
    }

    Value run_fast(std::string* out_buf = nullptr) {
        output_buf = out_buf;
        execute<false>();
        return return_value;
    }

    Value run_traced(std::string* out_buf = nullptr) {
        output_buf = out_buf;
        trace_jw = JsonWriter(4096);
        trace_jw.ch('[');
        trace_count = 0;
        execute<true>();
        trace_jw.ch(']');
        return return_value;
    }

    std::string take_trace_json() { return trace_jw.take(); }

private:
    const std::string& resolve_name(std::int64_t name_id) const {
        const auto it = program.id_to_name.find(name_id);
        if (it == program.id_to_name.end()) {
            throw Error(ErrorKind::NameError, "UndefinedName: unknown name id " + std::to_string(name_id));
        }
        return it->second;
    }

    void push_val(Value v) {
        if (stack.size() >= config.max_stack_depth) {
            throw Error(ErrorKind::MemoryError, "resource_limit: operand stack depth exceeded");
        }
        stack.push_back(std::move(v));
    }

    Value pop_val(const char* expected = "value") {
        if (stack.empty()) {
            throw Error(ErrorKind::RuntimeError, std::string("StackUnderflow: stack underflow while popping ") + expected);
        }
        Value v = std::move(stack.back());
        stack.pop_back();
        return v;
    }

    std::vector<Value> collect_args(std::size_t nargs) {
        if (stack.size() < nargs) {
            throw Error(ErrorKind::RuntimeError, "StackUnderflow: missing args for call");
        }
        std::vector<Value> out(nargs);
        for (std::size_t i = nargs; i > 0; --i) {
            out[i - 1] = std::move(stack.back());
            stack.pop_back();
        }
        return out;
    }

    std::vector<std::pair<std::string, Value>> pop_keywords(std::size_t nkw) {
        std::vector<std::pair<std::string, Value>> raw;
        raw.reserve(nkw);
        for (std::size_t i = 0; i < nkw; ++i) {
            Value val = pop_val("keyword value");
            const std::int64_t name_id = as_i64(pop_val("keyword name"));
            raw.emplace_back(resolve_name(name_id), std::move(val));
        }
        std::reverse(raw.begin(), raw.end());
        std::unordered_set<std::string> seen;
        for (const auto& kv : raw) {
            if (!seen.insert(kv.first).second) {
                throw Error(ErrorKind::TypeError, "multiple values for keyword '" + kv.first + "'");
            }
        }
        return raw;
    }

    void set_global(const std::string& name, Value v) {
        const auto it = globals_index.find(name);
        if (it != globals_index.end()) {
            globals_list[it->second].second = std::move(v);
        } else {
            globals_index[name] = globals_list.size();
            globals_list.emplace_back(name, std::move(v));
        }
    }

    void setdefault_global(const std::string& name, const Value& v) {
        if (!globals_index.contains(name)) {
            set_global(name, v);
        }
    }

    const Value* get_global(const std::string& name) const {
        const auto it = globals_index.find(name);
        if (it == globals_index.end()) return nullptr;
        return &globals_list[it->second].second;
    }

    void push_frame(
        std::int64_t func_id,
        std::vector<Value> args,
        std::size_t return_ip,
        std::vector<Value> closure_cells = {}
    ) {
        if (call_stack.size() >= config.max_call_depth) {
            throw Error(ErrorKind::RecursionError, "RecursionError: maximum recursion depth exceeded");
        }
        CallFrame f;
        f.func_id = func_id;
        f.return_ip = return_ip;
        f.initialized.assign(args.size(), true);
        f.locals = std::move(args);
        f.closure_cells = std::move(closure_cells);
        f.stack_depth = stack.size();
        call_stack.push_back(std::move(f));
    }

    Value build_closure(const IrInstr& ins) {
        if (ins.args.size() != 8) {
            throw Error(ErrorKind::RuntimeError, "invalid MAKE_CLOSURE arity");
        }
        const std::int64_t func_id = ins.args[0];
        const std::int64_t cell_count = ins.args[1];
        const std::int64_t pos_only = ins.args[2];
        const std::int64_t pos_count = ins.args[3];
        const std::int64_t kw_only = ins.args[4];
        const std::int64_t pos_def = ins.args[5];
        const std::int64_t kw_def = ins.args[6];
        const std::int64_t flags = ins.args[7];

        if (flags & CLOSURE_FLAG_LEGACY) {
            if (flags != CLOSURE_FLAG_LEGACY || pos_only != 0 || kw_only != 0 || pos_def != 0 || kw_def != 0) {
                throw Error(ErrorKind::RuntimeError, "invalid closure signature");
            }
            std::vector<Value> cells = collect_args(static_cast<std::size_t>(cell_count));
            if (!program.funcs.contains(func_id)) {
                throw Error(ErrorKind::RuntimeError, "UndefinedFunc: undefined user function " + std::to_string(func_id));
            }
            auto obj = make_rc<FuncObj>();
            obj->vm_func_id = func_id;
            obj->cells = std::move(cells);
            obj->legacy = true;
            obj->legacy_arity = static_cast<std::size_t>(pos_count);
            return Value::from_obj(Tag::Func, std::move(obj));
        }

        if (flags > (CLOSURE_FLAG_VARARGS | CLOSURE_FLAG_KWARGS)
            || pos_only > pos_count || pos_def > pos_count || kw_def > kw_only) {
            throw Error(ErrorKind::RuntimeError, "invalid closure signature");
        }
        const bool has_varargs = (flags & CLOSURE_FLAG_VARARGS) != 0;
        const bool has_kwargs = (flags & CLOSURE_FLAG_KWARGS) != 0;

        std::string kwarg_name;
        if (has_kwargs) kwarg_name = resolve_name(as_i64(pop_val("kwarg name")));
        std::string vararg_name;
        if (has_varargs) vararg_name = resolve_name(as_i64(pop_val("vararg name")));

        std::vector<std::pair<std::string, Value>> kw_defaults;
        kw_defaults.reserve(static_cast<std::size_t>(kw_def));
        for (std::int64_t i = 0; i < kw_def; ++i) {
            Value v = pop_val("keyword-only default value");
            const std::string& nm = resolve_name(as_i64(pop_val("keyword-only default name")));
            kw_defaults.emplace_back(nm, std::move(v));
        }
        std::reverse(kw_defaults.begin(), kw_defaults.end());

        std::vector<Value> pos_defaults = collect_args(static_cast<std::size_t>(pos_def));
        std::vector<std::string> param_names(static_cast<std::size_t>(pos_count + kw_only));
        for (std::size_t i = param_names.size(); i > 0; --i) {
            param_names[i - 1] = resolve_name(as_i64(pop_val("parameter name")));
        }

        std::vector<std::pair<std::string, Value>> defaults;
        const std::size_t def_start = static_cast<std::size_t>(pos_count - pos_def);
        for (std::size_t i = 0; i < pos_defaults.size(); ++i) {
            defaults.emplace_back(param_names[def_start + i], std::move(pos_defaults[i]));
        }
        for (auto& kv : kw_defaults) {
            defaults.push_back(std::move(kv));
        }

        std::vector<Value> cells = collect_args(static_cast<std::size_t>(cell_count));
        if (!program.funcs.contains(func_id)) {
            throw Error(ErrorKind::RuntimeError, "UndefinedFunc: undefined user function " + std::to_string(func_id));
        }

        auto obj = make_rc<FuncObj>();
        obj->vm_func_id = func_id;
        obj->cells = std::move(cells);
        obj->legacy = false;
        obj->parameter_names = std::move(param_names);
        obj->defaults = std::move(defaults);
        obj->positional_count = static_cast<std::size_t>(pos_count);
        obj->positional_only_count = static_cast<std::size_t>(pos_only);
        obj->has_varargs = has_varargs;
        obj->vararg_name = std::move(vararg_name);
        obj->has_kwargs = has_kwargs;
        obj->kwarg_name = std::move(kwarg_name);
        return Value::from_obj(Tag::Func, std::move(obj));
    }

    std::vector<Value> bind_closure_args(
        const FuncObj& fn,
        const std::vector<Value>& positional,
        const std::vector<std::pair<std::string, Value>>& keywords
    ) const {
        if (fn.legacy) {
            if (!keywords.empty()) {
                throw Error(ErrorKind::TypeError, "keyword arguments are unavailable for this legacy closure");
            }
            if (positional.size() != fn.legacy_arity) {
                throw Error(ErrorKind::TypeError, "expected " + std::to_string(fn.legacy_arity) + " positional arguments");
            }
            return positional;
        }
        if (!fn.has_varargs && positional.size() > fn.positional_count) {
            throw Error(ErrorKind::TypeError, "expected at most " + std::to_string(fn.positional_count) + " positional arguments");
        }
        const std::size_t pcount = fn.parameter_names.size();
        std::vector<Value> bound(pcount);
        std::vector<bool> assigned(pcount, false);
        const std::size_t npos = std::min(positional.size(), fn.positional_count);
        for (std::size_t i = 0; i < npos; ++i) {
            bound[i] = positional[i];
            assigned[i] = true;
        }
        Value extra_kw = make_dict();
        for (const auto& kv : keywords) {
            std::size_t idx = pcount;
            for (std::size_t i = 0; i < pcount; ++i) {
                if (fn.parameter_names[i] == kv.first) {
                    idx = i;
                    break;
                }
            }
            if (idx == pcount || idx < fn.positional_only_count) {
                if (!fn.has_kwargs) {
                    throw Error(ErrorKind::TypeError, "unexpected keyword argument '" + kv.first + "'");
                }
                dict_set(as_dict(extra_kw), make_str(kv.first), kv.second);
                continue;
            }
            if (assigned[idx]) {
                throw Error(ErrorKind::TypeError, "multiple values for argument '" + kv.first + "'");
            }
            bound[idx] = kv.second;
            assigned[idx] = true;
        }
        for (std::size_t i = 0; i < pcount; ++i) {
            if (!assigned[i]) {
                bool found_def = false;
                for (const auto& def : fn.defaults) {
                    if (def.first == fn.parameter_names[i]) {
                        bound[i] = def.second;
                        found_def = true;
                        break;
                    }
                }
                if (!found_def) {
                    throw Error(ErrorKind::TypeError, "missing required argument '" + fn.parameter_names[i] + "'");
                }
            }
        }
        if (fn.has_varargs) {
            std::vector<Value> varargs(positional.begin() + static_cast<std::ptrdiff_t>(npos), positional.end());
            bound.push_back(make_tuple(std::move(varargs)));
        }
        if (fn.has_kwargs) {
            bound.push_back(std::move(extra_kw));
        }
        return bound;
    }

    Value vm_resolve_attr(const Value& obj, const std::string& attr) {
        if (obj.tag == Tag::Module && as_module(obj).name == "sys" && attr == "argv") {
            if (!config.allow_host_io) {
                throw Error(ErrorKind::AttributeError, "module 'sys' has no attribute 'argv'");
            }
            if (sys_argv.tag != Tag::List) {
                sys_argv = make_list();
            }
            return sys_argv;
        }
        return detail::vm_get_attr(obj, attr, config.max_seq_len);
    }

    Value vm_call_builtin(
        std::int64_t func_id,
        const std::vector<Value>& args,
        const std::vector<std::pair<std::string, Value>>& kwargs = {}
    ) {
        if (func_id == 28) {
            throw UnsupportedFeatureSignal("unsupported_builtin:os_system", "os.system is not supported in browser Wasm VM");
        }
        if (func_id == 29) {
            throw UnsupportedFeatureSignal("unsupported_builtin:re_compile", "re.compile requires Pyodide fallback");
        }
        if (func_id == 1) {
            // input([prompt])
            if (!args.empty()) write_stdout(format_value(args[0], false));
#ifdef __EMSCRIPTEN__
            return make_str("");
#else
            if (!config.allow_host_io) return make_str("");
            std::cout.flush();
            std::string line;
            if (!std::getline(std::cin, line)) return make_str("");
            if (!line.empty() && line.back() == '\r') line.pop_back();
            return make_str(std::move(line));
#endif
        }
        if (func_id == 10) {
            if (!config.allow_host_io) {
                throw Error(ErrorKind::RuntimeError, "file I/O is disabled in sandboxed standalone VM");
            }
            return call_builtin(10, args, kwargs);
        }
        if (func_id == 11) {
            // getattr(obj, name[, default])
            if (args.size() < 2 || args.size() > 3) {
                throw Error(ErrorKind::TypeError, "getattr() expects 2 or 3 arguments");
            }
            if (args[1].tag != Tag::Str) {
                throw Error(ErrorKind::TypeError, "getattr(): attribute name must be string");
            }
            try {
                return vm_resolve_attr(args[0], as_str(args[1]).text);
            } catch (const Error& err) {
                if (err.kind == ErrorKind::AttributeError && args.size() == 3) {
                    return args[2];
                }
                throw;
            }
        }
        if (func_id == 12) {
            throw Error(ErrorKind::AttributeError, "setattr() is not supported on built-in objects");
        }
        if (func_id == 15) {
            // isinstance(obj, cls_or_tuple) — accepts type() strings or tuples of type strings.
            if (args.size() != 2) throw Error(ErrorKind::TypeError, "isinstance() expects 2 arguments");
            const std::string actual = detail::trace_type_name(args[0]);
            auto matches_one = [&](const Value& cls) -> bool {
                if (cls.tag != Tag::Str) throw Error(ErrorKind::TypeError, "isinstance() arg 2 must be a type or tuple of types");
                const std::string& want = as_str(cls).text;
                if (actual == want) return true;
                if (actual == "bool" && want == "int") return true;
                return false;
            };
            if (args[1].tag == Tag::Tuple) {
                for (const auto& t : as_tuple(args[1]).items) {
                    if (matches_one(t)) return Value::from_bool(true);
                }
                return Value::from_bool(false);
            }
            return Value::from_bool(matches_one(args[1]));
        }
        if (func_id == 16 && !args.empty()) {
            // Pre-bound set(iterable) against max_seq_len.
            Value res = make_set();
            Value it = get_iter(args[0]);
            Value item;
            while (iter_next(it, item)) {
                if (as_set(res).items.size() >= config.max_seq_len) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                }
                set_add(as_set(res), item);
            }
            return res;
        }
        return call_builtin(static_cast<int>(func_id), args, kwargs);
    }

    Value do_import(std::int64_t module_id) {
        switch (module_id) {
            case 0: {
                Value m = make_module("math");
                setdefault_global("math", m);
                return m;
            }
            case 1: {
                Value m = make_module("random");
                setdefault_global("random", m);
                return m;
            }
            case 2:
                throw UnsupportedFeatureSignal("unsupported_module:os", "module 'os' is not supported in browser Wasm VM");
            case 3:
                throw UnsupportedFeatureSignal("unsupported_module:re", "module 're' requires Pyodide fallback");
            case 4: {
                Value m = make_module("sys");
                setdefault_global("sys", m);
                return m;
            }
            case 5:
                return make_module("spacelang.std");
            default:
                throw Error(ErrorKind::RuntimeError, "UndefinedModule: undefined module id " + std::to_string(module_id));
        }
    }

    void check_seq_repeat_limit(const Value& seq, const Value& cnt_val) const {
        std::size_t base_len = 0;
        if (seq.tag == Tag::Str) base_len = as_str(seq).text.size();
        else if (seq.tag == Tag::List) base_len = as_list(seq).items.size();
        else if (seq.tag == Tag::Tuple) base_len = as_tuple(seq).items.size();
        else return;
        if (base_len == 0) return;
        if (cnt_val.tag == Tag::BigInt) {
            if (!as_bigint(cnt_val).is_negative()) {
                throw Error(ErrorKind::MemoryError, "resource_limit: repeated sequence exceeds limit");
            }
            return;
        }
        const std::int64_t n = as_i64(cnt_val);
        if (n > 0 && static_cast<std::uint64_t>(n) > static_cast<std::uint64_t>(config.max_seq_len / base_len)) {
            throw Error(ErrorKind::MemoryError, "resource_limit: repeated sequence exceeds limit");
        }
    }

    void raise_error(ErrorKind kind, const std::string& msg) {
        while (!try_stack.empty()) {
            TryFrame& active = try_stack.back();
            if (stack.size() > active.stack_depth) {
                stack.resize(active.stack_depth);
            }
            while (call_stack.size() > active.call_depth) {
                call_stack.pop_back();
            }
            if (active.stage == TryStage::Body && active.catch_ip != 0) {
                active.has_exc = true;
                active.exc_kind = kind;
                active.exc_msg = msg;
                active.stage = TryStage::Catch;
                ip = active.catch_ip;
                return;
            }
            if ((active.stage == TryStage::Body || active.stage == TryStage::Catch) && active.finally_ip != 0) {
                active.has_exc = true;
                active.exc_kind = kind;
                active.exc_msg = msg;
                active.stage = TryStage::Finally;
                ip = active.finally_ip;
                return;
            }
            try_stack.pop_back();
        }
        throw Error(kind, msg);
    }

    void handle_end_try() {
        if (try_stack.empty()) {
            throw Error(ErrorKind::ValueError, "ParseError: END_TRY without TRY");
        }
        TryFrame& frame = try_stack.back();
        if (frame.stage == TryStage::Body || frame.stage == TryStage::Catch) {
            if (frame.stage == TryStage::Catch) {
                frame.has_exc = false;
                frame.exc_msg.clear();
            }
            if (frame.finally_ip != 0) {
                frame.stage = TryStage::Finally;
                ip = frame.finally_ip;
                return;
            }
            const std::size_t end_ip = frame.end_ip;
            try_stack.pop_back();
            ip = end_ip;
            return;
        }
        // Finally stage complete.
        const bool rethrow = frame.has_exc;
        const ErrorKind ek = frame.exc_kind;
        const std::string em = frame.exc_msg;
        const std::size_t end_ip = frame.end_ip;
        try_stack.pop_back();
        if (rethrow) {
            raise_error(ek, em);
            return;
        }
        ip = end_ip;
    }

    void write_step_json(
        JsonWriter& jw,
        std::uint64_t step_num,
        std::size_t exec_ip,
        const IrInstr& ins,
        const Error* err
    ) {
        // Assign canonical deterministic heap ref IDs ("1", "2", ...) via BFS
        // starting from globals -> call_stack locals/cells -> operand_stack.
        // Zero dependence on raw heap addresses guarantees 100% identical ref IDs
        // across forward/backward deterministic replays without touching aot_runtime_standalone.hpp.
        constexpr std::size_t kMaxHeap = 256;
        detail::CanonicalRefMap refs;
        std::vector<Value> heap_order;
        if (config.include_heap) {
            std::unordered_set<const void*> enqueued;
            std::vector<Value> queue;
            queue.reserve(globals_list.size() + stack.size() + 32);
            auto enqueue_val = [&](const Value& v) {
                if (!detail::is_trace_heap_object(v)) return;
                if (enqueued.size() >= kMaxHeap) return;
                if (enqueued.insert(v.num.obj).second) {
                    (void)refs.id_for(v);
                    queue.push_back(v);
                }
            };
            for (const auto& kv : globals_list) enqueue_val(kv.second);
            for (const auto& f : call_stack) {
                for (std::size_t li = 0; li < f.locals.size(); ++li) {
                    if (li >= f.initialized.size() || !f.initialized[li]) continue;
                    const Value& lv = f.locals[li];
                    if (lv.tag == Tag::Cell) {
                        const auto& c = as_cell(lv);
                        if (c.initialized) enqueue_val(c.value);
                    }
                    enqueue_val(lv);
                }
                for (const auto& cv : f.closure_cells) enqueue_val(cv);
            }
            for (const auto& v : stack) enqueue_val(v);

            std::vector<Value> children;
            for (std::size_t qi = 0; qi < queue.size(); ++qi) {
                const Value cur = queue[qi];
                heap_order.push_back(cur);
                if (enqueued.size() >= kMaxHeap) continue;
                children.clear();
                detail::trace_children(cur, children);
                for (const auto& ch : children) enqueue_val(ch);
            }
        }

        jw.raw("{\"step\":");
        jw.uint_val(step_num);
        jw.raw(",\"ip\":");
        jw.uint_val(exec_ip);
        jw.raw(",\"opcode\":");
        jw.str_val(kIrOpcodeTable[static_cast<std::uint8_t>(ins.op)].name);
        jw.raw(",\"arg\":");
        if (ins.op == IrOp::PUSH_STR) {
            jw.uint_val(utf8_codepoint_len(ins.str_payload));
        } else if (ins.has_big_int) {
            jw.raw(ins.big_int.to_decimal_str());
        } else if (!ins.args.empty()) {
            jw.int_val(ins.args[0]);
        } else {
            jw.null_val();
        }
        jw.raw(",\"source_line\":");
        if (ins.line > 0) jw.int_val(ins.line);
        else jw.null_val();

        jw.raw(",\"operand_stack\":[");
        for (std::size_t i = 0; i < stack.size(); ++i) {
            if (i > 0) jw.ch(',');
            detail::write_trace_value_json(jw, stack[i], refs);
        }
        jw.raw("],\"call_stack\":[");
        for (std::size_t fi = 0; fi < call_stack.size(); ++fi) {
            if (fi > 0) jw.ch(',');
            const auto& f = call_stack[fi];
            jw.raw("{\"func\":");
            jw.str_val("func_" + std::to_string(f.func_id));
            jw.raw(",\"locals\":{");
            bool first_loc = true;
            for (std::size_t li = 0; li < f.locals.size(); ++li) {
                if (li >= f.initialized.size() || !f.initialized[li]) continue;
                const Value* pv = &f.locals[li];
                if (pv->tag == Tag::Cell) {
                    const auto& c = as_cell(*pv);
                    if (!c.initialized) continue;
                    pv = &c.value;
                }
                if (!first_loc) jw.ch(',');
                first_loc = false;
                jw.key("local_" + std::to_string(li));
                detail::write_trace_value_json(jw, *pv, refs);
            }
            jw.raw("}}");
        }
        jw.raw("],\"globals\":{");
        for (std::size_t gi = 0; gi < globals_list.size(); ++gi) {
            if (gi > 0) jw.ch(',');
            jw.key(globals_list[gi].first);
            detail::write_trace_value_json(jw, globals_list[gi].second, refs);
        }
        jw.raw("},\"heap\":{");
        if (config.include_heap) {
            bool first_heap = true;
            std::vector<Value> children;
            for (const Value& cur : heap_order) {
                const std::string& ref = refs.id_for(cur);
                children.clear();
                detail::trace_children(cur, children);
                std::set<std::string> child_refs;
                for (const auto& ch : children) {
                    if (detail::is_trace_heap_object(ch)) {
                        child_refs.insert(refs.id_for(ch));
                    }
                }
                if (!first_heap) jw.ch(',');
                first_heap = false;
                jw.key(ref);
                jw.raw("{\"type\":");
                jw.str_val(detail::trace_type_name(cur));
                jw.raw(",\"repr\":");
                jw.str_val(detail::trace_repr(cur));
                jw.raw(",\"refs\":[");
                bool first_ref = true;
                for (const auto& r : child_refs) {
                    if (!first_ref) jw.ch(',');
                    first_ref = false;
                    jw.str_val(r);
                }
                jw.raw("]}");
            }
        }
        jw.raw("},\"output\":");
        jw.str_val(output_buf != nullptr ? *output_buf : std::string_view{});
        jw.raw(",\"error\":");
        if (err != nullptr) jw.str_val(err->what());
        else jw.null_val();
        jw.ch('}');
    }

    void record_trace_step(std::size_t exec_ip, const IrInstr& ins, const Error* err) {
        if (trace_count > 0) trace_jw.ch(',');
        write_step_json(trace_jw, trace_count, exec_ip, ins, err);
        ++trace_count;
    }

    bool execute_one_opcode(std::size_t exec_ip, const IrInstr& ins) {
        const std::size_t n_instrs = program.instrs.size();
        bool halted = false;
        switch (ins.op) {
                    case IrOp::NOP:
                        ip += 1;
                        break;

                    case IrOp::DEF: {
                        const std::int64_t fid = ins.args[0];
                        const auto it = program.funcs.find(fid);
                        ip = (it != program.funcs.end()) ? it->second.second : (ip + 1);
                        break;
                    }

                    case IrOp::HALT:
                        if (!stack.empty()) {
                            return_value = pop_val("halt result");
                        }
                        halted = true;
                        break;

                    case IrOp::PUSH_INT:
                        if (ins.has_big_int) {
                            push_val(Value::from_bigint(ins.big_int));
                        } else {
                            push_val(Value::from_int(ins.args[0]));
                        }
                        ip += 1;
                        break;

                    case IrOp::PUSH_NONE:
                        push_val(Value::nil());
                        ip += 1;
                        break;

                    case IrOp::PUSH_STR:
                        push_val(make_str(ins.str_payload));
                        ip += 1;
                        break;

                    case IrOp::LOAD_GLOBAL: {
                        const std::string& nm = resolve_name(ins.args[0]);
                        const Value* found = get_global(nm);
                        if (found == nullptr) {
                            throw Error(ErrorKind::NameError, "UndefinedName: undefined global " + nm);
                        }
                        push_val(*found);
                        ip += 1;
                        break;
                    }

                    case IrOp::STORE_GLOBAL: {
                        const std::string& nm = resolve_name(ins.args[0]);
                        Value v = pop_val("global value");
                        set_global(nm, std::move(v));
                        ip += 1;
                        break;
                    }

                    case IrOp::LOAD_LOCAL: {
                        if (call_stack.empty()) {
                            throw Error(ErrorKind::NameError, "UndefinedName: LOAD_LOCAL outside function");
                        }
                        auto& frame = call_stack.back();
                        const std::int64_t slot = ins.args[0];
                        if (slot < 0 || static_cast<std::size_t>(slot) >= frame.locals.size()
                            || !frame.initialized[static_cast<std::size_t>(slot)]) {
                            throw Error(ErrorKind::NameError, "UndefinedName: undefined local slot " + std::to_string(slot));
                        }
                        const Value& lv = frame.locals[static_cast<std::size_t>(slot)];
                        if (lv.tag == Tag::Cell) {
                            const auto& cell = as_cell(lv);
                            if (!cell.initialized) {
                                throw Error(ErrorKind::NameError, "UndefinedName: undefined local slot " + std::to_string(slot));
                            }
                            push_val(cell.value);
                        } else {
                            push_val(lv);
                        }
                        ip += 1;
                        break;
                    }

                    case IrOp::STORE_LOCAL: {
                        if (call_stack.empty()) {
                            throw Error(ErrorKind::NameError, "UndefinedName: STORE_LOCAL outside function");
                        }
                        auto& frame = call_stack.back();
                        const std::int64_t slot = ins.args[0];
                        if (slot < 0 || slot > 65535) {
                            throw Error(ErrorKind::NameError, "invalid local slot " + std::to_string(slot));
                        }
                        Value v = pop_val("local value");
                        const auto uslot = static_cast<std::size_t>(slot);
                        if (frame.locals.size() <= uslot) {
                            frame.locals.resize(uslot + 1, Value::nil());
                            frame.initialized.resize(uslot + 1, false);
                        }
                        if (frame.locals[uslot].tag == Tag::Cell) {
                            auto& c = as_cell(frame.locals[uslot]);
                            c.value = std::move(v);
                            c.initialized = true;
                            frame.initialized[uslot] = true;
                        } else {
                            frame.locals[uslot] = std::move(v);
                            frame.initialized[uslot] = true;
                        }
                        ip += 1;
                        break;
                    }

                    case IrOp::CELLIFY: {
                        if (call_stack.empty()) {
                            throw Error(ErrorKind::NameError, "UndefinedName: CELLIFY outside function");
                        }
                        auto& frame = call_stack.back();
                        const std::int64_t slot = ins.args[0];
                        if (slot < 0 || slot > 65535) {
                            throw Error(ErrorKind::NameError, "invalid local slot " + std::to_string(slot));
                        }
                        const auto uslot = static_cast<std::size_t>(slot);
                        if (frame.locals.size() <= uslot) {
                            frame.locals.resize(uslot + 1, Value::nil());
                            frame.initialized.resize(uslot + 1, false);
                        }
                        if (frame.locals[uslot].tag != Tag::Cell) {
                            frame.locals[uslot] = make_cell(std::move(frame.locals[uslot]), frame.initialized[uslot]);
                        }
                        frame.initialized[uslot] = true;
                        ip += 1;
                        break;
                    }

                    case IrOp::LOAD_CELL_REF: {
                        if (call_stack.empty()) {
                            throw Error(ErrorKind::NameError, "UndefinedName: LOAD_CELL_REF outside function");
                        }
                        auto& frame = call_stack.back();
                        const std::int64_t slot = ins.args[0];
                        if (slot < 0 || static_cast<std::size_t>(slot) >= frame.locals.size()
                            || frame.locals[static_cast<std::size_t>(slot)].tag != Tag::Cell) {
                            throw Error(ErrorKind::NameError, "UndefinedName: local slot " + std::to_string(slot) + " is not a cell");
                        }
                        push_val(frame.locals[static_cast<std::size_t>(slot)]);
                        ip += 1;
                        break;
                    }

                    case IrOp::LOAD_DEREF: {
                        if (call_stack.empty()) {
                            throw Error(ErrorKind::NameError, "UndefinedName: LOAD_DEREF outside function");
                        }
                        auto& frame = call_stack.back();
                        const std::int64_t idx = ins.args[0];
                        if (idx < 0 || static_cast<std::size_t>(idx) >= frame.closure_cells.size()) {
                            throw Error(ErrorKind::NameError, "UndefinedName: undefined closure cell " + std::to_string(idx));
                        }
                        push_val(frame.closure_cells[static_cast<std::size_t>(idx)]);
                        ip += 1;
                        break;
                    }

                    case IrOp::OP: {
                        const int op_id = static_cast<int>(ins.args[0]);
                        Value rhs = pop_val("rhs");
                        Value lhs = pop_val("lhs");
                        if (op_id == 3 || op_id == 25) {
                            if ((lhs.tag == Tag::Str || lhs.tag == Tag::List || lhs.tag == Tag::Tuple) && is_int_like(rhs)) {
                                check_seq_repeat_limit(lhs, rhs);
                            } else if ((rhs.tag == Tag::Str || rhs.tag == Tag::List || rhs.tag == Tag::Tuple) && is_int_like(lhs)) {
                                check_seq_repeat_limit(rhs, lhs);
                            }
                        } else if (op_id == 1 || op_id == 23) {
                            if (lhs.tag == Tag::Str && rhs.tag == Tag::Str) {
                                const std::size_t lsz = as_str(lhs).text.size();
                                const std::size_t rsz = as_str(rhs).text.size();
                                if (lsz > config.max_seq_len || rsz > config.max_seq_len - lsz) {
                                    throw Error(ErrorKind::MemoryError, "resource_limit: string concatenation exceeds limit");
                                }
                            }
                            if (lhs.tag == Tag::List && rhs.tag == Tag::List) {
                                const std::size_t lsz = as_list(lhs).items.size();
                                const std::size_t rsz = as_list(rhs).items.size();
                                if (lsz > config.max_seq_len || rsz > config.max_seq_len - lsz) {
                                    throw Error(ErrorKind::MemoryError, "resource_limit: list concatenation exceeds limit");
                                }
                            }
                            if (lhs.tag == Tag::Tuple && rhs.tag == Tag::Tuple) {
                                const std::size_t lsz = as_tuple(lhs).items.size();
                                const std::size_t rsz = as_tuple(rhs).items.size();
                                if (lsz > config.max_seq_len || rsz > config.max_seq_len - lsz) {
                                    throw Error(ErrorKind::MemoryError, "resource_limit: tuple concatenation exceeds limit");
                                }
                            }
                        }
                        push_val(binop(op_id, lhs, rhs, false, config.max_seq_len));
                        ip += 1;
                        break;
                    }

                    case IrOp::UNARY_INVERT: {
                        Value operand = pop_val("unary operand");
                        push_val(unary_invert(operand));
                        ip += 1;
                        break;
                    }

                    case IrOp::STACK: {
                        const std::int64_t sid = ins.args[0];
                        if (sid == 1) {
                            if (stack.empty()) throw Error(ErrorKind::RuntimeError, "StackUnderflow: dup requires 1 value");
                            push_val(stack.back());
                        } else if (sid == 2) {
                            if (stack.size() < 2) throw Error(ErrorKind::RuntimeError, "StackUnderflow: swap requires 2 values");
                            std::swap(stack[stack.size() - 1], stack[stack.size() - 2]);
                        } else if (sid == 3) {
                            if (stack.empty()) throw Error(ErrorKind::RuntimeError, "StackUnderflow: drop requires 1 value");
                            stack.pop_back();
                        } else if (sid == 4) {
                            if (stack.size() < 2) throw Error(ErrorKind::RuntimeError, "StackUnderflow: over requires 2 values");
                            Value second = stack[stack.size() - 2];
                            push_val(std::move(second));
                        } else if (sid == 5) {
                            if (stack.size() < 3) throw Error(ErrorKind::RuntimeError, "StackUnderflow: rot requires 3 values");
                            const std::size_t n = stack.size();
                            Value a = std::move(stack[n - 3]);
                            stack[n - 3] = std::move(stack[n - 2]);
                            stack[n - 2] = std::move(stack[n - 1]);
                            stack[n - 1] = std::move(a);
                        } else {
                            throw Error(ErrorKind::ValueError, "ParseError: unsupported stack op " + std::to_string(sid));
                        }
                        ip += 1;
                        break;
                    }

                    case IrOp::BUILD_LIST: {
                        const std::int64_t raw_count = ins.args[0];
                        if (raw_count < 0 || static_cast<std::uint64_t>(raw_count) > static_cast<std::uint64_t>(config.max_seq_len)) {
                            throw Error(ErrorKind::MemoryError, "resource_limit: list size exceeds limit");
                        }
                        const auto count = static_cast<std::size_t>(raw_count);
                        push_val(make_list(collect_args(count)));
                        ip += 1;
                        break;
                    }

                    case IrOp::BUILD_TUPLE: {
                        const std::int64_t raw_count = ins.args[0];
                        if (raw_count < 0 || static_cast<std::uint64_t>(raw_count) > static_cast<std::uint64_t>(config.max_seq_len)) {
                            throw Error(ErrorKind::MemoryError, "resource_limit: tuple size exceeds limit");
                        }
                        const auto count = static_cast<std::size_t>(raw_count);
                        push_val(make_tuple(collect_args(count)));
                        ip += 1;
                        break;
                    }

                    case IrOp::BUILD_DICT: {
                        const std::int64_t raw_count = ins.args[0];
                        if (raw_count < 0 || static_cast<std::uint64_t>(raw_count) > static_cast<std::uint64_t>(config.max_seq_len)) {
                            throw Error(ErrorKind::MemoryError, "resource_limit: dict size exceeds limit");
                        }
                        const auto count = static_cast<std::size_t>(raw_count);
                        std::vector<std::pair<Value, Value>> pairs;
                        pairs.reserve(count);
                        for (std::size_t i = 0; i < count; ++i) {
                            Value v = pop_val("dict value");
                            Value k = pop_val("dict key");
                            pairs.emplace_back(std::move(k), std::move(v));
                        }
                        std::reverse(pairs.begin(), pairs.end());
                        Value d = make_dict();
                        for (auto& kv : pairs) dict_set(as_dict(d), kv.first, std::move(kv.second), config.max_seq_len);
                        push_val(std::move(d));
                        ip += 1;
                        break;
                    }

                    case IrOp::BUILD_SET: {
                        const std::int64_t raw_count = ins.args[0];
                        if (raw_count < 0 || static_cast<std::uint64_t>(raw_count) > static_cast<std::uint64_t>(config.max_seq_len)) {
                            throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                        }
                        const auto count = static_cast<std::size_t>(raw_count);
                        push_val(make_set_from(collect_args(count)));
                        ip += 1;
                        break;
                    }

                    case IrOp::BUILD_SLICE: {
                        Value step = pop_val("slice step");
                        Value upper = pop_val("slice upper bound");
                        Value lower = pop_val("slice lower bound");
                        push_val(build_slice(lower, upper, step));
                        ip += 1;
                        break;
                    }

                    case IrOp::CONCAT: {
                        const std::int64_t raw_count = ins.args[0];
                        if (raw_count < 0 || static_cast<std::uint64_t>(raw_count) > static_cast<std::uint64_t>(config.max_seq_len)) {
                            throw Error(ErrorKind::MemoryError, "resource_limit: concat exceeds limit");
                        }
                        const auto count = static_cast<std::size_t>(raw_count);
                        auto parts = collect_args(count);
                        std::size_t total = 0;
                        for (const auto& p : parts) {
                            std::size_t part_sz = 0;
                            if (p.tag == Tag::Str) part_sz = as_str(p).text.size();
                            else if (p.tag == Tag::List) part_sz = as_list(p).items.size();
                            else if (p.tag == Tag::Tuple) part_sz = as_tuple(p).items.size();
                            if (part_sz > config.max_seq_len || total > config.max_seq_len - part_sz) {
                                throw Error(ErrorKind::MemoryError, "resource_limit: concat exceeds limit");
                            }
                            total += part_sz;
                        }
                        push_val(concat_values(parts));
                        ip += 1;
                        break;
                    }

                    case IrOp::LIST_EXTEND: {
                        Value iterable = pop_val("list iterable");
                        Value target = pop_val("list");
                        if (target.tag != Tag::List) {
                            throw Error(ErrorKind::TypeError, "LIST_EXTEND target must be a list");
                        }
                        list_extend(target, iterable, config.max_seq_len);
                        push_val(std::move(target));
                        ip += 1;
                        break;
                    }

                    case IrOp::DICT_MERGE: {
                        Value mapping = pop_val("keyword mapping");
                        Value target = pop_val("keyword arguments");
                        dict_update(target, mapping, true, config.max_seq_len);
                        push_val(std::move(target));
                        ip += 1;
                        break;
                    }

                    case IrOp::DICT_UPDATE: {
                        Value mapping = pop_val("dictionary mapping");
                        Value target = pop_val("dictionary");
                        dict_update(target, mapping, false, config.max_seq_len);
                        push_val(std::move(target));
                        ip += 1;
                        break;
                    }

                    case IrOp::INDEX: {
                        Value key = pop_val("key");
                        Value container = pop_val("container");
                        push_val(index_get(container, key));
                        ip += 1;
                        break;
                    }

                    case IrOp::STORE_INDEX: {
                        Value key = pop_val("index key");
                        Value container = pop_val("index container");
                        Value value = pop_val("index value");
                        index_set(container, key, std::move(value), config.max_seq_len);
                        ip += 1;
                        break;
                    }

                    case IrOp::GET_ATTR: {
                        const std::string& attr = resolve_name(ins.args[0]);
                        Value obj = pop_val("object");
                        push_val(vm_resolve_attr(obj, attr));
                        ip += 1;
                        break;
                    }

                    case IrOp::STORE_ATTR: {
                        const std::string& attr = resolve_name(ins.args[0]);
                        Value obj = pop_val("attribute object");
                        Value val = pop_val("attribute value");
                        store_attr(obj, attr, val);
                        ip += 1;
                        break;
                    }

                    case IrOp::UNPACK_SEQUENCE: {
                        const std::int64_t raw_count = ins.args[0];
                        if (raw_count < 0
                            || static_cast<std::uint64_t>(raw_count) > static_cast<std::uint64_t>(config.max_seq_len)
                            || (config.max_stack_depth > 0
                                && static_cast<std::uint64_t>(raw_count) > static_cast<std::uint64_t>(config.max_stack_depth))) {
                            throw Error(ErrorKind::MemoryError, "resource_limit: unpack count exceeds limit");
                        }
                        const auto count = static_cast<std::size_t>(raw_count);
                        Value seq = pop_val("unpack value");
                        auto items = unpack_sequence(seq, count);
                        for (std::size_t i = items.size(); i > 0; --i) {
                            push_val(std::move(items[i - 1]));
                        }
                        ip += 1;
                        break;
                    }

                    case IrOp::GET_ITER: {
                        Value iterable = pop_val("iterable");
                        push_val(get_iter(iterable));
                        ip += 1;
                        break;
                    }

                    case IrOp::FOR_ITER: {
                        const std::int64_t target = ins.args[0];
                        if (target < 0 || static_cast<std::uint64_t>(target) >= static_cast<std::uint64_t>(n_instrs)) {
                            throw Error(ErrorKind::RuntimeError, "JumpOutOfRange: jump target out of range");
                        }
                        if (stack.empty()) {
                            throw Error(ErrorKind::RuntimeError, "StackUnderflow: stack underflow while iterating");
                        }
                        Value next_item;
                        if (iter_next(stack.back(), next_item)) {
                            push_val(std::move(next_item));
                            ip += 1;
                        } else {
                            stack.pop_back();
                            ip = static_cast<std::size_t>(target);
                        }
                        break;
                    }

                    case IrOp::MAKE_CLOSURE:
                        push_val(build_closure(ins));
                        ip += 1;
                        break;

                    case IrOp::CALL_USER: {
                        const std::int64_t fid = ins.args[0];
                        const auto nargs = static_cast<std::size_t>(ins.args[1]);
                        const auto fit = program.funcs.find(fid);
                        if (fit == program.funcs.end()) {
                            throw Error(ErrorKind::RuntimeError, "UndefinedFunc: undefined user function " + std::to_string(fid));
                        }
                        auto args = collect_args(nargs);
                        push_frame(fid, std::move(args), ip + 1);
                        ip = fit->second.first;
                        break;
                    }

                    case IrOp::CALL_BUILTIN: {
                        const std::int64_t bid = ins.args[0];
                        const auto nargs = static_cast<std::size_t>(ins.args[1]);
                        auto args = collect_args(nargs);
                        push_val(vm_call_builtin(bid, args));
                        ip += 1;
                        break;
                    }

                    case IrOp::CALL_BUILTIN_KW: {
                        // Stack order matches vm_py.py:869: keywords pushed first (below), positional on top!
                        const std::int64_t bid = ins.args[0];
                        const auto npos = static_cast<std::size_t>(ins.args[1]);
                        const auto nkw = static_cast<std::size_t>(ins.args[2]);
                        auto positional = collect_args(npos);
                        auto kwargs = pop_keywords(nkw);
                        push_val(vm_call_builtin(bid, positional, kwargs));
                        ip += 1;
                        break;
                    }

                    case IrOp::CALL_BUILTIN_EX: {
                        const std::int64_t bid = ins.args[0];
                        Value kw_dict = pop_val("keyword arguments");
                        Value pos_list = pop_val("positional arguments");
                        if (pos_list.tag != Tag::List || kw_dict.tag != Tag::Dict) {
                            throw Error(ErrorKind::TypeError, "invalid expanded call arguments");
                        }
                        std::vector<std::pair<std::string, Value>> kws;
                        for (const auto& kv : as_dict(kw_dict).items) {
                            if (kv.first.tag != Tag::Str) throw Error(ErrorKind::TypeError, "keywords must be strings");
                            kws.emplace_back(as_str(kv.first).text, kv.second);
                        }
                        push_val(vm_call_builtin(bid, as_list(pos_list).items, kws));
                        ip += 1;
                        break;
                    }

                    case IrOp::CALL_METHOD: {
                        const std::string& mname = resolve_name(ins.args[0]);
                        const auto nargs = static_cast<std::size_t>(ins.args[1]);
                        auto margs = collect_args(nargs);
                        Value obj = pop_val("method object");
                        push_val(detail::vm_call_method(obj, mname, margs, config.max_seq_len));
                        ip += 1;
                        break;
                    }

                    case IrOp::CALL_OBJ:
                    case IrOp::CALL_OBJ_KW:
                    case IrOp::CALL_OBJ_EX: {
                        std::vector<Value> positional;
                        std::vector<std::pair<std::string, Value>> keywords;
                        Value callee;
                        if (ins.op == IrOp::CALL_OBJ_EX) {
                            Value kw_dict = pop_val("keyword arguments");
                            Value pos_list = pop_val("positional arguments");
                            if (pos_list.tag != Tag::List || kw_dict.tag != Tag::Dict) {
                                throw Error(ErrorKind::TypeError, "invalid expanded call arguments");
                            }
                            callee = pop_val("callable");
                            positional = as_list(pos_list).items;
                            for (const auto& kv : as_dict(kw_dict).items) {
                                if (kv.first.tag != Tag::Str) throw Error(ErrorKind::TypeError, "keywords must be strings");
                                keywords.emplace_back(as_str(kv.first).text, kv.second);
                            }
                        } else {
                            const auto npos = static_cast<std::size_t>(ins.args[0]);
                            const auto nkw = (ins.op == IrOp::CALL_OBJ) ? 0U : static_cast<std::size_t>(ins.args[1]);
                            if (nkw > 0) keywords = pop_keywords(nkw);
                            positional = collect_args(npos);
                            callee = pop_val("callable");
                        }
                        if (callee.tag != Tag::Func) {
                            throw Error(ErrorKind::TypeError, "object is not callable");
                        }
                        Rc<FuncObj> keep = Rc<FuncObj>::retain(&as_func(callee));
                        const FuncObj& fn = *keep;
                        if (fn.variadic_builtin) {
                            if (!keywords.empty()) {
                                throw Error(ErrorKind::TypeError, "keyword arguments are unsupported for this built-in callable");
                            }
                            push_val(fn.fn(positional, fn.cells));
                            ip += 1;
                        } else if (fn.vm_func_id >= 0) {
                            const auto fit = program.funcs.find(fn.vm_func_id);
                            if (fit == program.funcs.end()) {
                                throw Error(ErrorKind::RuntimeError, "UndefinedFunc: undefined user function " + std::to_string(fn.vm_func_id));
                            }
                            auto bound = bind_closure_args(fn, positional, keywords);
                            push_frame(fn.vm_func_id, std::move(bound), ip + 1, fn.cells);
                            ip = fit->second.first;
                        } else {
                            push_val(call_obj(callee, positional, keywords));
                            ip += 1;
                        }
                        break;
                    }

                    case IrOp::IMPORT:
                        push_val(do_import(ins.args[0]));
                        ip += 1;
                        break;

                    case IrOp::JMP: {
                        const std::int64_t target = ins.args[0];
                        if (target < 0 || static_cast<std::uint64_t>(target) >= static_cast<std::uint64_t>(n_instrs)) {
                            throw Error(ErrorKind::RuntimeError, "JumpOutOfRange: jump target out of range");
                        }
                        ip = static_cast<std::size_t>(target);
                        break;
                    }

                    case IrOp::JZ: {
                        const std::int64_t target = ins.args[0];
                        if (target < 0 || static_cast<std::uint64_t>(target) >= static_cast<std::uint64_t>(n_instrs)) {
                            throw Error(ErrorKind::RuntimeError, "JumpOutOfRange: jump target out of range");
                        }
                        Value cond = pop_val("condition");
                        ip = !truthy(cond) ? static_cast<std::size_t>(target) : (ip + 1);
                        break;
                    }

                    case IrOp::JNZ: {
                        const std::int64_t target = ins.args[0];
                        if (target < 0 || static_cast<std::uint64_t>(target) >= static_cast<std::uint64_t>(n_instrs)) {
                            throw Error(ErrorKind::RuntimeError, "JumpOutOfRange: jump target out of range");
                        }
                        Value cond = pop_val("condition");
                        ip = truthy(cond) ? static_cast<std::size_t>(target) : (ip + 1);
                        break;
                    }

                    case IrOp::TRY: {
                        const std::int64_t c_ip = ins.args[0];
                        const std::int64_t f_ip = ins.args[1];
                        if ((c_ip != 0 && (c_ip < 0 || static_cast<std::uint64_t>(c_ip) >= static_cast<std::uint64_t>(n_instrs)))
                            || (f_ip != 0 && (f_ip < 0 || static_cast<std::uint64_t>(f_ip) >= static_cast<std::uint64_t>(n_instrs)))) {
                            throw Error(ErrorKind::RuntimeError, "JumpOutOfRange: try target out of range");
                        }
                        const auto eit = program.try_end_by_ip.find(exec_ip);
                        const std::size_t end_ip = (eit != program.try_end_by_ip.end()) ? eit->second : (exec_ip + 1);
                        TryFrame tf;
                        tf.catch_ip = static_cast<std::size_t>(c_ip);
                        tf.finally_ip = static_cast<std::size_t>(f_ip);
                        tf.end_ip = end_ip;
                        tf.stage = TryStage::Body;
                        tf.call_depth = call_stack.size();
                        tf.stack_depth = stack.size();
                        try_stack.push_back(std::move(tf));
                        ip += 1;
                        break;
                    }

                    case IrOp::END_TRY:
                        handle_end_try();
                        break;

                    case IrOp::RAISE: {
                        Value exc_val = pop_val("exception");
                        const std::string msg = format_value(exc_val, false);
                        if (try_stack.empty()) {
                            throw Error(ErrorKind::RuntimeError, msg);
                        }
                        raise_error(ErrorKind::RuntimeError, msg);
                        break;
                    }

                    case IrOp::RET: {
                        Value val = pop_val("return value");
                        if (call_stack.empty()) {
                            try_stack.clear();
                            return_value = std::move(val);
                            halted = true;
                            break;
                        }
                        const std::size_t depth = call_stack.size();
                        while (!try_stack.empty() && try_stack.back().call_depth >= depth) {
                            try_stack.pop_back();
                        }
                        CallFrame frame = std::move(call_stack.back());
                        call_stack.pop_back();
                        if (stack.size() > frame.stack_depth) {
                            stack.resize(frame.stack_depth);
                        }
                        ip = frame.return_ip;
                        push_val(std::move(val));
                        break;
                    }
                }
        return halted;
    }

    template <bool Traced>
    void execute() {
        const std::size_t n_instrs = program.instrs.size();
        while (ip < n_instrs) {
            if (config.max_steps > 0 && steps >= config.max_steps) {
                if constexpr (Traced) {
                    truncated = true;
                    return;
                } else {
                    throw Error(ErrorKind::RuntimeError, "StepLimitError: execution exceeded max_steps (" + std::to_string(config.max_steps) + ")");
                }
            }
            ++steps;
            const std::size_t exec_ip = ip;
            const IrInstr& ins = program.instrs[exec_ip];
            bool halted = false;
            try {
                halted = execute_one_opcode(exec_ip, ins);
            } catch (const Error& err) {
                if constexpr (Traced) {
                    record_trace_step(exec_ip, ins, &err);
                }
                if (try_stack.empty()) {
                    throw;
                }
                raise_error(err.kind, err.what());
                continue;
            }
            if constexpr (Traced) {
                record_trace_step(exec_ip, ins, nullptr);
            }
            if (halted) break;
        }
    }
};

// ------------------------------------------------------------------ On-Demand Trace Session
// Keeps a single live forward cursor + deterministic step-0 replay inside the
// Worker/VM so main-thread memory stays O(1) up to 314,159+ steps.

namespace detail {

struct TraceSessionState {
    std::uint64_t session_id = 0;
    IrProgram program;
    VmConfig config;
    std::uint64_t rng_seed = DEFAULT_SESSION_RNG_SEED;
    std::uint64_t total_steps = 0;
    bool truncated = false;
    std::string final_output;
    std::string terminal_error;

    std::unique_ptr<StandaloneVM> cursor_vm;
    std::string cursor_output;
    std::int64_t cursor_step = -1;
    std::string cached_step_json;
};

SP_TLS_HIDDEN inline bool& has_active_trace_session() noexcept {
    static thread_local bool active = false;
    return active;
}

SP_TLS_HIDDEN inline std::unique_ptr<TraceSessionState>& active_trace_session() noexcept {
    static thread_local std::unique_ptr<TraceSessionState> session;
    return session;
}

SP_TLS_HIDDEN inline std::uint64_t next_trace_session_id() noexcept {
    static thread_local std::uint64_t counter = 0;
    return ++counter;
}

inline void close_active_trace_session() noexcept {
    if (!has_active_trace_session()) return;
    auto& slot = active_trace_session();
    if (slot) {
        slot->cursor_vm.reset();
        slot.reset();
        break_all_cycles();
    }
    has_active_trace_session() = false;
}

inline void reset_session_cursor(TraceSessionState& s) {
    s.cursor_vm.reset();
    break_all_cycles();
    s.cursor_output.clear();
    s.cursor_step = -1;
    s.cached_step_json.clear();
    default_random_rng().reseed(s.rng_seed);
    s.cursor_vm = std::make_unique<StandaloneVM>(s.program, s.config);
}

inline void advance_session_to(
    TraceSessionState& s,
    std::uint64_t target_step,
    std::vector<std::string>* backward_prefetch = nullptr
) {
    if (s.cursor_step == static_cast<std::int64_t>(target_step) && !s.cached_step_json.empty()) {
        return;
    }
    const bool is_backward_replay =
        static_cast<bool>(s.cursor_vm) && static_cast<std::int64_t>(target_step) < s.cursor_step;
    if (!s.cursor_vm || is_backward_replay) {
        reset_session_cursor(s);
    }
    const std::uint64_t prefetch_start = (is_backward_replay && backward_prefetch != nullptr)
        ? ((target_step + 1ULL > BACKWARD_PREFETCH_WINDOW) ? (target_step + 1ULL - BACKWARD_PREFETCH_WINDOW) : 0ULL)
        : target_step;

    BigIntLimitsGuard bi_guard(s.config.max_int_bits, s.config.max_str_digits);
    StdoutCaptureGuard io_guard(&s.cursor_output, s.config.max_output_chars);

    while (s.cursor_step < static_cast<std::int64_t>(target_step)) {
        const std::uint64_t next_idx = static_cast<std::uint64_t>(s.cursor_step + 1);
        const bool is_target = (next_idx == target_step);
        const bool should_emit = is_target || (next_idx >= prefetch_start && backward_prefetch != nullptr);
        JsonWriter step_jw(should_emit ? 512 : 0);
        const auto status = s.cursor_vm->step_one(
            next_idx, &s.cursor_output, should_emit ? &step_jw : nullptr
        );
        if (status == StandaloneVM::StepStatus::EndOfProgram) {
            throw Error(ErrorKind::IndexError, "trace step index out of range");
        }
        s.cursor_step = static_cast<std::int64_t>(next_idx);
        if (is_target) {
            s.cached_step_json = step_jw.take();
            break;
        }
        if (should_emit && backward_prefetch != nullptr) {
            backward_prefetch->push_back(step_jw.take());
        }
        if (status == StandaloneVM::StepStatus::Halted || status == StandaloneVM::StepStatus::UncaughtError) {
            throw Error(ErrorKind::IndexError, "trace step index out of range");
        }
    }
}

}  // namespace detail

// ------------------------------------------------------------------ High-Level JSON APIs
// Shared identically by native CLI probe (`tests/cpp/spvm_probe.cpp`) and Emscripten Wasm (`wasm/spvm_wasm.cpp`).

inline IrProgram parse_source_for_mode(std::string_view source, std::string_view mode) {
    if (mode == "sp") return decode_sp(source);
    if (mode == "asm" || mode == "spasm") return assemble_spasm(source);
    throw UnsupportedFeatureSignal("unsupported_mode:" + std::string(mode), "mode '" + std::string(mode) + "' requires Python compiler");
}

inline std::string vm_trace_open_json(
    std::string_view source,
    std::string_view mode,
    std::uint64_t max_steps = DEFAULT_TRACE_MAX_STEPS,
    std::uint64_t rng_seed = 0ULL
) {
    detail::close_active_trace_session();
    const std::uint64_t eff_max_steps = (max_steps == 0ULL) ? DEFAULT_TRACE_MAX_STEPS : max_steps;
    const std::uint64_t eff_seed = (rng_seed == 0ULL) ? DEFAULT_SESSION_RNG_SEED : rng_seed;

    JsonWriter jw(1024);
    try {
        auto session = std::make_unique<detail::TraceSessionState>();
        session->session_id = detail::next_trace_session_id();
        session->config.max_steps = eff_max_steps;
        session->rng_seed = eff_seed;
        session->program = parse_source_for_mode(source, mode);

        // Pass 1: Fast zero-JSON counting run with deterministic RNG seed.
        {
            RuntimeGuard count_guard;
            BigIntLimitsGuard bi_guard(session->config.max_int_bits, session->config.max_str_digits);
            StdoutCaptureGuard io_guard(&session->final_output, session->config.max_output_chars);
            default_random_rng().reseed(session->rng_seed);
            StandaloneVM counter(session->program, session->config);
            std::uint64_t count = 0;
            while (count < eff_max_steps) {
                const auto st = counter.step_one(count, &session->final_output, nullptr);
                if (st == StandaloneVM::StepStatus::EndOfProgram) {
                    break;
                }
                ++count;
                if (st == StandaloneVM::StepStatus::Halted) {
                    break;
                }
                if (st == StandaloneVM::StepStatus::UncaughtError) {
                    session->terminal_error = counter.uncaught_error;
                    break;
                }
            }
            if (count == eff_max_steps && !counter.halted_state && counter.ip < session->program.instrs.size()) {
                session->truncated = true;
            }
            session->total_steps = count;
        }

        // Pass 2: Initialize persistent cursor at step 0 (if program has >= 1 step).
        std::string first_step_json;
        if (session->total_steps > 0) {
            detail::advance_session_to(*session, 0);
            first_step_json = session->cached_step_json;
        }

        const std::uint64_t sid = session->session_id;
        const std::uint64_t total = session->total_steps;
        const bool trunc = session->truncated;
        const std::string out_copy = session->final_output;
        const std::string term_err = session->terminal_error;
        detail::has_active_trace_session() = true;
        detail::active_trace_session() = std::move(session);

        jw.raw("{\"ok\":true,\"session_id\":");
        jw.uint_val(sid);
        jw.raw(",\"total_steps\":");
        jw.uint_val(total);
        jw.raw(",\"truncated\":");
        jw.bool_val(trunc);
        jw.raw(",\"first_step\":");
        if (!first_step_json.empty()) jw.raw(first_step_json);
        else jw.null_val();
        jw.raw(",\"output\":");
        jw.str_val(out_copy);
        jw.raw(",\"terminal_error\":");
        if (!term_err.empty()) jw.str_val(term_err);
        else jw.null_val();
        jw.raw(",\"error\":null,\"fallback_reason\":null}");
        return jw.take();
    } catch (const LegacyV0Signal& sig) {
        detail::close_active_trace_session();
        jw.raw("{\"ok\":false,\"session_id\":0,\"total_steps\":0,\"truncated\":false,\"first_step\":null,\"output\":\"\",\"terminal_error\":null,\"error\":");
        jw.str_val(sig.what());
        jw.raw(",\"fallback_reason\":\"legacy_v0\"}");
        return jw.take();
    } catch (const UnsupportedFeatureSignal& sig) {
        detail::close_active_trace_session();
        jw.raw("{\"ok\":false,\"session_id\":0,\"total_steps\":0,\"truncated\":false,\"first_step\":null,\"output\":\"\",\"terminal_error\":null,\"error\":");
        jw.str_val(sig.what());
        jw.raw(",\"fallback_reason\":");
        jw.str_val(sig.reason);
        jw.ch('}');
        return jw.take();
    } catch (const std::exception& exc) {
        detail::close_active_trace_session();
        jw.raw("{\"ok\":false,\"session_id\":0,\"total_steps\":0,\"truncated\":false,\"first_step\":null,\"output\":\"\",\"terminal_error\":null,\"error\":");
        jw.str_val(exc.what());
        jw.raw(",\"fallback_reason\":null}");
        return jw.take();
    }
}

inline std::string vm_trace_step_json(std::uint64_t session_id, std::uint64_t step_index) {
    JsonWriter jw(1024);
    try {
        if (!detail::has_active_trace_session()) {
            throw Error(ErrorKind::RuntimeError, "trace session expired or invalid");
        }
        auto& slot = detail::active_trace_session();
        if (!slot || slot->session_id != session_id) {
            throw Error(ErrorKind::RuntimeError, "trace session expired or invalid");
        }
        if (step_index >= slot->total_steps) {
            throw Error(ErrorKind::IndexError, "trace step index out of range");
        }
        std::vector<std::string> prefetch;
        detail::advance_session_to(*slot, step_index, &prefetch);
        jw.raw("{\"ok\":true,\"session_id\":");
        jw.uint_val(session_id);
        jw.raw(",\"step\":");
        jw.raw(slot->cached_step_json);
        jw.raw(",\"prefetch\":[");
        for (std::size_t i = 0; i < prefetch.size(); ++i) {
            if (i > 0) jw.ch(',');
            jw.raw(prefetch[i]);
        }
        jw.raw("],\"error\":null}");
        return jw.take();
    } catch (const std::exception& exc) {
        jw.raw("{\"ok\":false,\"session_id\":");
        jw.uint_val(session_id);
        jw.raw(",\"step\":null,\"prefetch\":[],\"error\":");
        jw.str_val(exc.what());
        jw.ch('}');
        return jw.take();
    }
}

inline std::string vm_trace_close_json() {
    detail::close_active_trace_session();
    return "{\"ok\":true}";
}

inline std::string vm_run_json(
    std::string_view source,
    std::string_view mode,
    std::uint64_t max_steps = DEFAULT_RUN_MAX_STEPS
) {
    detail::close_active_trace_session();
    RuntimeGuard rt_guard;
    VmConfig cfg;
    cfg.max_steps = (max_steps == 0ULL) ? DEFAULT_RUN_MAX_STEPS : max_steps;
    BigIntLimitsGuard bi_guard(cfg.max_int_bits, cfg.max_str_digits);
    std::string out_buf;
    StdoutCaptureGuard io_guard(&out_buf, cfg.max_output_chars);

    JsonWriter jw(512);
    std::uint64_t executed_steps = 0;
    try {
        IrProgram prog = parse_source_for_mode(source, mode);
        StandaloneVM vm(prog, cfg);
        Value ret = Value::nil();
        try {
            ret = vm.run_fast(&out_buf);
            executed_steps = vm.steps;
        } catch (const ExitSignal& sig) {
            ret = Value::from_int(sig.code);
            executed_steps = vm.steps;
        } catch (...) {
            executed_steps = vm.steps;
            throw;
        }
        jw.raw("{\"ok\":true,\"output\":");
        jw.str_val(out_buf);
        jw.raw(",\"result\":");
        jw.str_val(format_value(ret, true));
        jw.raw(",\"result_type\":");
        jw.str_val(detail::trace_type_name(ret));
        jw.raw(",\"steps\":");
        jw.uint_val(executed_steps);
        jw.raw(",\"error\":null,\"fallback_reason\":null}");
        return jw.take();
    } catch (const LegacyV0Signal& sig) {
        jw.raw("{\"ok\":false,\"output\":");
        jw.str_val(out_buf);
        jw.raw(",\"result\":null,\"result_type\":null,\"steps\":0,\"error\":");
        jw.str_val(sig.what());
        jw.raw(",\"fallback_reason\":\"legacy_v0\"}");
        return jw.take();
    } catch (const UnsupportedFeatureSignal& sig) {
        jw.raw("{\"ok\":false,\"output\":");
        jw.str_val(out_buf);
        jw.raw(",\"result\":null,\"result_type\":null,\"steps\":0,\"error\":");
        jw.str_val(sig.what());
        jw.raw(",\"fallback_reason\":");
        jw.str_val(sig.reason);
        jw.ch('}');
        return jw.take();
    } catch (const std::exception& exc) {
        jw.raw("{\"ok\":false,\"output\":");
        jw.str_val(out_buf);
        jw.raw(",\"result\":null,\"result_type\":null,\"steps\":");
        jw.uint_val(executed_steps);
        jw.raw(",\"error\":");
        jw.str_val(exc.what());
        jw.raw(",\"fallback_reason\":null}");
        return jw.take();
    }
}

inline std::string vm_trace_json(
    std::string_view source,
    std::string_view mode,
    std::uint64_t max_steps = DEFAULT_TRACE_MAX_STEPS
) {
    detail::close_active_trace_session();
    RuntimeGuard rt_guard;
    VmConfig cfg;
    cfg.max_steps = (max_steps == 0ULL) ? DEFAULT_TRACE_MAX_STEPS : max_steps;
    BigIntLimitsGuard bi_guard(cfg.max_int_bits, cfg.max_str_digits);
    std::string out_buf;
    StdoutCaptureGuard io_guard(&out_buf, cfg.max_output_chars);

    JsonWriter jw(512);
    try {
        IrProgram prog = parse_source_for_mode(source, mode);
        StandaloneVM vm(prog, cfg);
        try {
            (void)vm.run_traced(&out_buf);
        } catch (const ExitSignal&) {
            // sys.exit terminates trace cleanly after recorded steps.
            vm.trace_jw.ch(']');
        }
        const std::string trace_arr = vm.take_trace_json();
        jw.buf.reserve(trace_arr.size() + out_buf.size() + 128);
        jw.raw("{\"ok\":true,\"trace\":");
        jw.raw(trace_arr);
        jw.raw(",\"truncated\":");
        jw.bool_val(vm.truncated);
        jw.raw(",\"output\":");
        jw.str_val(out_buf);
        jw.raw(",\"error\":null,\"fallback_reason\":null}");
        return jw.take();
    } catch (const LegacyV0Signal& sig) {
        jw.raw("{\"ok\":false,\"trace\":[],\"truncated\":false,\"output\":");
        jw.str_val(out_buf);
        jw.raw(",\"error\":");
        jw.str_val(sig.what());
        jw.raw(",\"fallback_reason\":\"legacy_v0\"}");
        return jw.take();
    } catch (const UnsupportedFeatureSignal& sig) {
        jw.raw("{\"ok\":false,\"trace\":[],\"truncated\":false,\"output\":");
        jw.str_val(out_buf);
        jw.raw(",\"error\":");
        jw.str_val(sig.what());
        jw.raw(",\"fallback_reason\":");
        jw.str_val(sig.reason);
        jw.ch('}');
        return jw.take();
    } catch (const std::exception& exc) {
        jw.raw("{\"ok\":false,\"trace\":[],\"truncated\":false,\"output\":");
        jw.str_val(out_buf);
        jw.raw(",\"error\":");
        jw.str_val(exc.what());
        jw.raw(",\"fallback_reason\":null}");
        return jw.take();
    }
}

inline std::string vm_convert_json(std::string_view source, std::string_view src_kind) {
    BigIntLimitsGuard bi_guard(1'048'576, 4300);
    JsonWriter jw(512);
    try {
        if (src_kind != "sp" && src_kind != "spasm") {
            throw UnsupportedFeatureSignal("unsupported_mode:" + std::string(src_kind), "source kind '" + std::string(src_kind) + "' requires Python compiler");
        }
        IrProgram prog = (src_kind == "sp") ? decode_sp(source) : assemble_spasm(source);
        jw.raw("{\"ok\":true,\"texts\":{");
        if (src_kind == "spasm") {
            std::string sp_text;
            try {
                sp_text = encode_sp(prog, true, false);
            } catch (const Error&) {
                sp_text = encode_sp(prog, true, true);
            }
            jw.key("sp");
            jw.str_val(sp_text);
        } else {
            jw.key("spasm");
            jw.str_val(disassemble_spasm(prog));
        }
        jw.raw("},\"error\":null,\"fallback_reason\":null}");
        return jw.take();
    } catch (const LegacyV0Signal& sig) {
        jw.raw("{\"ok\":false,\"texts\":{},\"error\":");
        jw.str_val(sig.what());
        jw.raw(",\"fallback_reason\":\"legacy_v0\"}");
        return jw.take();
    } catch (const UnsupportedFeatureSignal& sig) {
        jw.raw("{\"ok\":false,\"texts\":{},\"error\":");
        jw.str_val(sig.what());
        jw.raw(",\"fallback_reason\":");
        jw.str_val(sig.reason);
        jw.ch('}');
        return jw.take();
    } catch (const std::exception& exc) {
        jw.raw("{\"ok\":false,\"texts\":{},\"error\":");
        jw.str_val(exc.what());
        jw.raw(",\"fallback_reason\":null}");
        return jw.take();
    }
}

inline std::string vm_annotate_json(std::string_view spasm_src) {
    BigIntLimitsGuard bi_guard(1'048'576, 4300);
    JsonWriter jw(512);
    try {
        const std::string text = annotate_spasm(spasm_src);
        jw.raw("{\"ok\":true,\"text\":");
        jw.str_val(text);
        jw.raw(",\"error\":null,\"fallback_reason\":null}");
        return jw.take();
    } catch (const LegacyV0Signal& sig) {
        jw.raw("{\"ok\":false,\"text\":null,\"error\":");
        jw.str_val(sig.what());
        jw.raw(",\"fallback_reason\":\"legacy_v0\"}");
        return jw.take();
    } catch (const std::exception& exc) {
        jw.raw("{\"ok\":false,\"text\":null,\"error\":");
        jw.str_val(exc.what());
        jw.raw(",\"fallback_reason\":null}");
        return jw.take();
    }
}

}  // namespace sp
