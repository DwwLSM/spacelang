#pragma once

// =============================================================================
// Core Module: csrc/sp_codec_asm.hpp  (.sp v1/v2 Codec & .spasm Assembler/Disassembler)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - Opcode IDs 0..48 match `spacelang/ir.py` `OPCODE_SPECS` 1:1.
//     - Wire format v2 uses header `[55, 2]` with UTF-8 byte-encoded `PUSH_STR`,
//       zigzag relative jumps, and optional embedded name table (`49`). Wire
//       format v1 (`[55, 1]`) is decoded with full Unicode scalar validation.
//     - Legacy v0 streams (non-55 first token or v0-only `.spasm` mnemonics)
//       raise `LegacyV0Signal` so browser `/studio` routes them to Pyodide
//       cleanly rather than duplicating `compat_v0.py`.
//   Ownership & Boundaries:
//     - Pure portable C++20; zero CPython or Emscripten dependencies.
//     - Reuses `sp::std_k::lex_sp_ascii()` for ~600 MB/s `.sp` lexing.
//   Concurrency & Complexity:
//     - Stateless free functions; O(N) decode/encode/assemble/disassemble.
//   Why Not:
//     - Why signal `LegacyV0Signal` instead of porting `compat_v0.py` to C++?
//       Legacy v0 is frozen read-only history; keeping it out of the Wasm core
//       saves ~400 LOC and binary size while preserving 100% browser compat.
// =============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "sp_bigint.hpp"
#include "sp_json.hpp"
#include "std_kernels.hpp"

namespace sp {

inline constexpr std::int64_t SP_MAGIC_PREFIX = 55;
inline constexpr std::int64_t SP_FORMAT_VERSION = 2;
inline constexpr std::int64_t NAME_TABLE_MARKER = 49;
inline constexpr std::int64_t SP_MAX_LINE = 65535;
inline constexpr std::size_t SP_MAX_STRING_CHUNK = 1000;

inline constexpr std::int64_t CLOSURE_FLAG_VARARGS = 1;
inline constexpr std::int64_t CLOSURE_FLAG_KWARGS = 2;
inline constexpr std::int64_t CLOSURE_FLAG_LEGACY = 4;

// Thrown when input uses legacy v0 wire format or v0-only `.spasm` mnemonics so
// browser `/studio` and Python wrappers transparently fall back to `compat_v0`.
struct LegacyV0Signal : std::runtime_error {
    explicit LegacyV0Signal(const std::string& msg) : std::runtime_error(msg) {}
};

enum class CodecErrorKind : std::uint8_t {
    Lex,
    Parse,
    Encoding,
    Value,
};

// Structured domain error inheriting `sp::Error` so Wasm/standalone callers
// keep catching `const sp::Error&` unchanged while Python pybind11 bindings
// translate directly to `LexError` / `ParseError` / `EncodingError` / `ValueError`.
struct CodecError : Error {
    CodecErrorKind codec_kind;
    int err_line = 0;
    int err_ip = 0;
    bool has_line = false;
    bool has_ip = false;
    std::string err_msg;

    static std::string format_what(CodecErrorKind k, bool has_l, int l, const std::string& m) {
        if (k == CodecErrorKind::Value) return m;
        const char* prefix = (k == CodecErrorKind::Lex)
            ? "LexError"
            : (k == CodecErrorKind::Parse ? "ParseError" : "EncodingError");
        if (has_l) {
            return std::string(prefix) + "(line=" + std::to_string(l) + "): " + m;
        }
        return std::string(prefix) + ": " + m;
    }

    CodecError(CodecErrorKind k, std::string m)
        : Error(ErrorKind::ValueError, format_what(k, false, 0, m)),
          codec_kind(k),
          err_msg(std::move(m)) {}

    CodecError(CodecErrorKind k, int line, int ip, std::string m)
        : Error(ErrorKind::ValueError, format_what(k, true, line, m)),
          codec_kind(k),
          err_line(line),
          err_ip(ip),
          has_line(true),
          has_ip(true),
          err_msg(std::move(m)) {}
};

// Subclass of CodecError raised when a `.name` ID exceeds signed int64 range:
// standalone C++/Wasm catches it cleanly as a ParseError with zero signed
// overflow UB, while Python bindings fall back to arbitrary-precision `_assemble_python`.
struct NameIdOverflowError : CodecError {
    NameIdOverflowError(int line, int ip, std::string m)
        : CodecError(CodecErrorKind::Parse, line, ip, std::move(m)) {}
};

enum class IrOp : std::uint8_t {
    NOP = 0,
    PUSH_INT = 1,
    LOAD_LOCAL = 2,
    STORE_LOCAL = 3,
    LOAD_GLOBAL = 4,
    STORE_GLOBAL = 5,
    OP = 6,
    CALL_USER = 7,
    CALL_BUILTIN = 8,
    CALL_METHOD = 9,
    JMP = 10,
    JZ = 11,
    JNZ = 12,
    STACK = 13,
    INDEX = 14,
    PUSH_STR = 15,
    RET = 16,
    DEF = 17,
    PUSH_NONE = 18,
    GET_ATTR = 19,
    STORE_ATTR = 20,
    STORE_INDEX = 21,
    GET_ITER = 22,
    FOR_ITER = 23,
    BUILD_LIST = 24,
    BUILD_TUPLE = 25,
    BUILD_DICT = 26,
    BUILD_SET = 27,
    BUILD_SLICE = 28,
    CONCAT = 29,
    UNPACK_SEQUENCE = 30,
    LIST_EXTEND = 31,
    DICT_MERGE = 32,
    DICT_UPDATE = 33,
    UNARY_INVERT = 34,
    CALL_OBJ = 35,
    CALL_OBJ_KW = 36,
    CALL_OBJ_EX = 37,
    CALL_BUILTIN_KW = 38,
    CALL_BUILTIN_EX = 39,
    MAKE_CLOSURE = 40,
    CELLIFY = 41,
    LOAD_CELL_REF = 42,
    LOAD_DEREF = 43,
    IMPORT = 44,
    TRY = 45,
    END_TRY = 46,
    RAISE = 47,
    HALT = 48,
};

enum class IrArgKind : std::uint8_t {
    NONE = 0,
    UINT,
    ZIGZAG_INT,
    NAME,
    JUMP,
    OPT_JUMP,
    FUNC,
    BUILTIN,
    BINOP,
    STACKOP,
    MODULE,
    FLAGS,
    STR_PAYLOAD,
};

struct IrOpcodeMeta {
    IrOp op;
    const char* name;
    std::uint8_t arity;
    IrArgKind kinds[8];
};

inline constexpr IrOpcodeMeta kIrOpcodeTable[49] = {
    {IrOp::NOP,             "NOP",             0, {}},
    {IrOp::PUSH_INT,        "PUSH_INT",        1, {IrArgKind::ZIGZAG_INT}},
    {IrOp::LOAD_LOCAL,      "LOAD_LOCAL",      1, {IrArgKind::UINT}},
    {IrOp::STORE_LOCAL,     "STORE_LOCAL",     1, {IrArgKind::UINT}},
    {IrOp::LOAD_GLOBAL,     "LOAD_GLOBAL",     1, {IrArgKind::NAME}},
    {IrOp::STORE_GLOBAL,    "STORE_GLOBAL",    1, {IrArgKind::NAME}},
    {IrOp::OP,              "OP",              1, {IrArgKind::BINOP}},
    {IrOp::CALL_USER,       "CALL_USER",       2, {IrArgKind::FUNC, IrArgKind::UINT}},
    {IrOp::CALL_BUILTIN,    "CALL_BUILTIN",    2, {IrArgKind::BUILTIN, IrArgKind::UINT}},
    {IrOp::CALL_METHOD,     "CALL_METHOD",     2, {IrArgKind::NAME, IrArgKind::UINT}},
    {IrOp::JMP,             "JMP",             1, {IrArgKind::JUMP}},
    {IrOp::JZ,              "JZ",              1, {IrArgKind::JUMP}},
    {IrOp::JNZ,             "JNZ",             1, {IrArgKind::JUMP}},
    {IrOp::STACK,           "STACK",           1, {IrArgKind::STACKOP}},
    {IrOp::INDEX,           "INDEX",           0, {}},
    {IrOp::PUSH_STR,        "PUSH_STR",        1, {IrArgKind::STR_PAYLOAD}},
    {IrOp::RET,             "RET",             0, {}},
    {IrOp::DEF,             "DEF",             2, {IrArgKind::FUNC, IrArgKind::UINT}},
    {IrOp::PUSH_NONE,       "PUSH_NONE",       0, {}},
    {IrOp::GET_ATTR,        "GET_ATTR",        1, {IrArgKind::NAME}},
    {IrOp::STORE_ATTR,      "STORE_ATTR",      1, {IrArgKind::NAME}},
    {IrOp::STORE_INDEX,     "STORE_INDEX",     0, {}},
    {IrOp::GET_ITER,        "GET_ITER",        0, {}},
    {IrOp::FOR_ITER,        "FOR_ITER",        1, {IrArgKind::JUMP}},
    {IrOp::BUILD_LIST,      "BUILD_LIST",      1, {IrArgKind::UINT}},
    {IrOp::BUILD_TUPLE,     "BUILD_TUPLE",     1, {IrArgKind::UINT}},
    {IrOp::BUILD_DICT,      "BUILD_DICT",      1, {IrArgKind::UINT}},
    {IrOp::BUILD_SET,       "BUILD_SET",       1, {IrArgKind::UINT}},
    {IrOp::BUILD_SLICE,     "BUILD_SLICE",     0, {}},
    {IrOp::CONCAT,          "CONCAT",          1, {IrArgKind::UINT}},
    {IrOp::UNPACK_SEQUENCE, "UNPACK_SEQUENCE", 1, {IrArgKind::UINT}},
    {IrOp::LIST_EXTEND,     "LIST_EXTEND",     0, {}},
    {IrOp::DICT_MERGE,      "DICT_MERGE",      0, {}},
    {IrOp::DICT_UPDATE,     "DICT_UPDATE",     0, {}},
    {IrOp::UNARY_INVERT,    "UNARY_INVERT",    0, {}},
    {IrOp::CALL_OBJ,        "CALL_OBJ",        1, {IrArgKind::UINT}},
    {IrOp::CALL_OBJ_KW,     "CALL_OBJ_KW",     2, {IrArgKind::UINT, IrArgKind::UINT}},
    {IrOp::CALL_OBJ_EX,     "CALL_OBJ_EX",     0, {}},
    {IrOp::CALL_BUILTIN_KW, "CALL_BUILTIN_KW", 3, {IrArgKind::BUILTIN, IrArgKind::UINT, IrArgKind::UINT}},
    {IrOp::CALL_BUILTIN_EX, "CALL_BUILTIN_EX", 1, {IrArgKind::BUILTIN}},
    {IrOp::MAKE_CLOSURE,    "MAKE_CLOSURE",    8, {IrArgKind::FUNC, IrArgKind::UINT, IrArgKind::UINT, IrArgKind::UINT, IrArgKind::UINT, IrArgKind::UINT, IrArgKind::UINT, IrArgKind::FLAGS}},
    {IrOp::CELLIFY,         "CELLIFY",         1, {IrArgKind::UINT}},
    {IrOp::LOAD_CELL_REF,   "LOAD_CELL_REF",   1, {IrArgKind::UINT}},
    {IrOp::LOAD_DEREF,      "LOAD_DEREF",      1, {IrArgKind::UINT}},
    {IrOp::IMPORT,          "IMPORT",          1, {IrArgKind::MODULE}},
    {IrOp::TRY,             "TRY",             2, {IrArgKind::OPT_JUMP, IrArgKind::OPT_JUMP}},
    {IrOp::END_TRY,         "END_TRY",         0, {}},
    {IrOp::RAISE,           "RAISE",           0, {}},
    {IrOp::HALT,            "HALT",            0, {}},
};

inline std::uint64_t encode_zigzag_u64(std::int64_t value) noexcept {
    if (value >= 0) return static_cast<std::uint64_t>(value) * 2ULL;
    const std::uint64_t mag = std::uint64_t{0} - static_cast<std::uint64_t>(value);
    return mag * 2ULL - 1ULL;
}

inline std::int64_t decode_zigzag_i64(std::uint64_t value) noexcept {
    if ((value & 1ULL) == 0ULL) return static_cast<std::int64_t>(value >> 1);
    const std::uint64_t mag = (value + 1ULL) >> 1;
    return static_cast<std::int64_t>(std::uint64_t{0} - mag);
}

inline void append_utf8_cp(std::string& out, std::uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        throw Error(ErrorKind::ValueError, "invalid Unicode scalar value");
    }
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline bool validate_and_decode_utf8(std::string_view bytes, std::vector<std::uint32_t>* out_cps = nullptr) {
    std::size_t i = 0;
    const std::size_t n = bytes.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(bytes[i]);
        std::uint32_t cp = 0;
        if (b0 < 0x80u) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1 >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(bytes[i + 1]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            cp = (static_cast<std::uint32_t>(b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp < 0x80u) return false;  // overlong
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2 >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(bytes[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(bytes[i + 2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            cp = (static_cast<std::uint32_t>(b0 & 0x0Fu) << 12)
               | (static_cast<std::uint32_t>(b1 & 0x3Fu) << 6)
               | (b2 & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3 >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(bytes[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(bytes[i + 2]);
            const unsigned char b3 = static_cast<unsigned char>(bytes[i + 3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            cp = (static_cast<std::uint32_t>(b0 & 0x07u) << 18)
               | (static_cast<std::uint32_t>(b1 & 0x3Fu) << 12)
               | (static_cast<std::uint32_t>(b2 & 0x3Fu) << 6)
               | (b3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            i += 4;
        } else {
            return false;
        }
        if (out_cps != nullptr) out_cps->push_back(cp);
    }
    return true;
}

struct IrInstr {
    IrOp op = IrOp::NOP;
    std::vector<std::int64_t> args;
    std::string str_payload;  // UTF-8 string for PUSH_STR
    BigInt big_int;
    bool has_big_int = false;
    int line = 0;
};

struct IrProgram {
    std::vector<IrInstr> instrs;
    std::map<std::string, std::int64_t> names;
    // Insertion-ordered mirrors of `names` / `labels` used to preserve Python
    // dict ordering in `.sp` name tables, `.spasm` output, and bindings.
    std::vector<std::pair<std::string, std::int64_t>> name_order;
    std::unordered_map<std::int64_t, std::string> id_to_name;
    std::map<std::string, std::int64_t> labels;
    std::vector<std::pair<std::string, std::int64_t>> label_order;
    std::unordered_map<std::int64_t, std::pair<std::size_t, std::size_t>> funcs;
    std::unordered_map<std::size_t, std::size_t> try_end_by_ip;
    std::vector<std::array<std::int64_t, 4>> try_table;
};

inline void rebuild_program_tables(IrProgram& prog) {
    prog.id_to_name.clear();
    for (const auto& kv : prog.names) {
        prog.id_to_name[kv.second] = kv.first;
    }
    prog.funcs.clear();
    prog.try_end_by_ip.clear();
    prog.try_table.clear();

    std::vector<std::size_t> def_ips;
    for (std::size_t idx = 0; idx < prog.instrs.size(); ++idx) {
        if (prog.instrs[idx].op == IrOp::DEF) def_ips.push_back(idx);
    }
    for (std::size_t pos = 0; pos < def_ips.size(); ++pos) {
        const std::size_t def_ip = def_ips[pos];
        const std::int64_t fid = prog.instrs[def_ip].args.empty() ? -1 : prog.instrs[def_ip].args[0];
        if (fid < 0) {
            throw CodecError(
                CodecErrorKind::Parse,
                prog.instrs[def_ip].line,
                static_cast<int>(def_ip),
                "DEF func_id must be >= 0"
            );
        }
        if (prog.funcs.contains(fid)) {
            throw CodecError(
                CodecErrorKind::Parse,
                prog.instrs[def_ip].line,
                static_cast<int>(def_ip),
                "duplicate DEF func_id " + std::to_string(fid)
            );
        }
        std::size_t end_ip = (pos + 1 < def_ips.size()) ? def_ips[pos + 1] : prog.instrs.size();
        std::size_t last_ret = std::string::npos;
        for (std::size_t i = def_ip + 1; i < end_ip; ++i) {
            if (prog.instrs[i].op == IrOp::RET) last_ret = i;
        }
        if (last_ret != std::string::npos) {
            end_ip = last_ret + 1;
        } else {
            for (std::size_t i = def_ip + 1; i < end_ip; ++i) {
                if (prog.instrs[i].op == IrOp::HALT) {
                    end_ip = i;
                    break;
                }
            }
        }
        prog.funcs[fid] = {def_ip + 1, end_ip};
    }

    struct PendingTry {
        std::size_t try_ip;
        int remaining_ends;
        std::int64_t catch_ip;
        std::int64_t finally_ip;
    };
    std::vector<PendingTry> pending;
    for (std::size_t idx = 0; idx < prog.instrs.size(); ++idx) {
        const auto& ins = prog.instrs[idx];
        if (ins.op == IrOp::TRY) {
            const std::int64_t c_ip = ins.args.size() > 0 ? ins.args[0] : 0;
            const std::int64_t f_ip = ins.args.size() > 1 ? ins.args[1] : 0;
            const int expected = 1 + (c_ip != 0 ? 1 : 0) + (f_ip != 0 ? 1 : 0);
            pending.push_back({idx, expected, c_ip, f_ip});
        } else if (ins.op == IrOp::END_TRY) {
            if (pending.empty()) {
                throw CodecError(CodecErrorKind::Parse, ins.line, static_cast<int>(idx), "END_TRY without TRY");
            }
            pending.back().remaining_ends -= 1;
            if (pending.back().remaining_ends == 0) {
                const PendingTry active = pending.back();
                pending.pop_back();
                prog.try_end_by_ip[active.try_ip] = idx + 1;
                prog.try_table.push_back({
                    static_cast<std::int64_t>(active.try_ip),
                    static_cast<std::int64_t>(idx + 1),
                    active.catch_ip,
                    active.finally_ip,
                });
            }
        }
    }
    if (!pending.empty()) {
        const int last_line = prog.instrs.empty() ? 0 : prog.instrs.back().line;
        throw CodecError(
            CodecErrorKind::Parse,
            last_line,
            static_cast<int>(prog.instrs.size()),
            "TRY without END_TRY"
        );
    }
}

inline std::size_t decode_utf8_cp_at(std::string_view text, std::size_t pos, std::uint32_t& cp) noexcept {
    const auto b0 = static_cast<unsigned char>(text[pos]);
    const std::size_t n = text.size();
    if (b0 < 0x80u) {
        cp = b0;
        return 1;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < n) {
        const auto b1 = static_cast<unsigned char>(text[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            cp = (static_cast<std::uint32_t>(b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            return 2;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        const auto b1 = static_cast<unsigned char>(text[pos + 1]);
        const auto b2 = static_cast<unsigned char>(text[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            cp = (static_cast<std::uint32_t>(b0 & 0x0Fu) << 12)
               | (static_cast<std::uint32_t>(b1 & 0x3Fu) << 6)
               | (b2 & 0x3Fu);
            return 3;
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        const auto b1 = static_cast<unsigned char>(text[pos + 1]);
        const auto b2 = static_cast<unsigned char>(text[pos + 2]);
        const auto b3 = static_cast<unsigned char>(text[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            cp = (static_cast<std::uint32_t>(b0 & 0x07u) << 18)
               | (static_cast<std::uint32_t>(b1 & 0x3Fu) << 12)
               | (static_cast<std::uint32_t>(b2 & 0x3Fu) << 6)
               | (b3 & 0x3Fu);
            return 4;
        }
    }
    cp = b0;
    return 1;
}

inline std::vector<std::string_view> split_python_lines(std::string_view src) {
    std::vector<std::string_view> lines;
    if (src.empty()) return lines;
    const std::size_t n = src.size();
    std::size_t start = 0;
    std::size_t i = 0;
    while (i < n) {
        std::uint32_t cp = 0;
        const std::size_t adv = decode_utf8_cp_at(src, i, cp);
        const bool boundary = cp == '\n' || cp == '\r' || cp == 0x0Bu || cp == 0x0Cu
            || (cp >= 0x1Cu && cp <= 0x1Eu) || cp == 0x85u || cp == 0x2028u || cp == 0x2029u;
        if (boundary) {
            lines.push_back(src.substr(start, i - start));
            if (cp == '\r' && i + adv < n && src[i + adv] == '\n') {
                i += adv + 1;
            } else {
                i += adv;
            }
            start = i;
        } else {
            i += adv;
        }
    }
    if (start < n) lines.push_back(src.substr(start, n - start));
    return lines;
}

// ------------------------------------------------------------------ .sp v1/v2 Decoder

inline IrProgram decode_sp_tokens(const std::vector<std::int64_t>& values) {
    IrProgram prog;
    if (values.empty()) {
        return prog;
    }
    if (values[0] != SP_MAGIC_PREFIX) {
        throw LegacyV0Signal("legacy v0 .sp stream requires compat_v0 fallback");
    }
    if (values.size() < 2) {
        throw CodecError(CodecErrorKind::Parse, 1, 0, "truncated SpaceLang format header");
    }
    const std::int64_t version = values[1];
    if (version != 1 && version != 2) {
        throw CodecError(
            CodecErrorKind::Parse,
            2,
            1,
            "unsupported SpaceLang format version " + std::to_string(version)
        );
    }

    auto take_nonneg = [&](std::size_t& idx, int line_no) -> std::int64_t {
        if (idx >= values.size()) {
            throw CodecError(
                CodecErrorKind::Parse,
                line_no,
                static_cast<int>(idx),
                "missing integer argument"
            );
        }
        const std::int64_t v = values[idx++];
        if (v < 0) {
            throw CodecError(
                CodecErrorKind::Parse,
                line_no,
                static_cast<int>(idx - 1),
                "arguments must be non-negative integers"
            );
        }
        return v;
    };

    std::size_t i = 2;
    while (i < values.size()) {
        const int op_index = static_cast<int>(i);
        const std::int64_t op_code = values[i];
        const int op_line = static_cast<int>(i + 1);
        ++i;
        if (op_code == NAME_TABLE_MARKER) {
            if (prog.instrs.empty() || prog.instrs.back().op != IrOp::HALT) {
                throw CodecError(
                    CodecErrorKind::Parse,
                    op_line,
                    op_index,
                    "embedded name table must follow HALT"
                );
            }
            const std::int64_t len = take_nonneg(i, op_line);
            if (static_cast<std::uint64_t>(len) != static_cast<std::uint64_t>(values.size() - i)) {
                throw CodecError(
                    CodecErrorKind::Parse,
                    op_line,
                    op_index,
                    "invalid embedded name table length"
                );
            }
            std::string json_text;
            json_text.reserve(static_cast<std::size_t>(len));
            for (std::size_t k = i; k < values.size(); ++k) {
                if (values[k] < 0 || values[k] > 0x10FFFF || (values[k] >= 0xD800 && values[k] <= 0xDFFF)) {
                    throw CodecError(
                        CodecErrorKind::Parse,
                        op_line,
                        op_index,
                        "invalid embedded name table: invalid Unicode scalar value"
                    );
                }
                append_utf8_cp(json_text, static_cast<std::uint32_t>(values[k]));
            }
            prog.name_order.clear();
            try {
                prog.names = parse_name_table_json(json_text, &prog.name_order);
            } catch (const Error& err) {
                throw CodecError(
                    CodecErrorKind::Parse,
                    op_line,
                    op_index,
                    std::string("invalid embedded name table: ") + err.what()
                );
            }
            break;
        }
        if (op_code < 0 || op_code >= 49) {
            throw CodecError(
                CodecErrorKind::Parse,
                op_line,
                op_index,
                "unknown opcode " + std::to_string(op_code)
            );
        }
        const IrOpcodeMeta& meta = kIrOpcodeTable[op_code];
        const std::int64_t ip = static_cast<std::int64_t>(prog.instrs.size());
        IrInstr ins;
        ins.op = meta.op;
        ins.line = op_line;

        if (meta.op == IrOp::PUSH_STR) {
            const std::int64_t len = take_nonneg(i, op_line);
            if (static_cast<std::uint64_t>(len) > static_cast<std::uint64_t>(values.size() - i)) {
                throw CodecError(
                    CodecErrorKind::Parse,
                    op_line,
                    op_index,
                    "incomplete PUSH_STR payload"
                );
            }
            if (version == 2) {
                ins.str_payload.reserve(static_cast<std::size_t>(len));
                for (std::int64_t k = 0; k < len; ++k) {
                    const std::int64_t bv = values[i++];
                    if (bv < 0 || bv > 255) {
                        throw CodecError(
                            CodecErrorKind::Parse,
                            op_line,
                            op_index,
                            "PUSH_STR UTF-8 byte " + std::to_string(bv) + " out of range 0..255"
                        );
                    }
                    ins.str_payload.push_back(static_cast<char>(static_cast<unsigned char>(bv)));
                }
                if (!validate_and_decode_utf8(ins.str_payload)) {
                    throw CodecError(
                        CodecErrorKind::Parse,
                        op_line,
                        op_index,
                        "invalid UTF-8 in PUSH_STR"
                    );
                }
            } else {
                for (std::int64_t k = 0; k < len; ++k) {
                    const std::int64_t cp = values[i++];
                    if (cp < 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
                        throw CodecError(
                            CodecErrorKind::Parse,
                            op_line,
                            op_index,
                            "invalid Unicode scalar value " + std::to_string(cp) + " in v1 PUSH_STR"
                        );
                    }
                    append_utf8_cp(ins.str_payload, static_cast<std::uint32_t>(cp));
                }
            }
        } else {
            ins.args.reserve(meta.arity);
            for (std::uint8_t a = 0; a < meta.arity; ++a) {
                const std::int64_t raw = take_nonneg(i, op_line);
                const IrArgKind kind = meta.kinds[a];
                if (kind == IrArgKind::ZIGZAG_INT) {
                    ins.args.push_back(decode_zigzag_i64(static_cast<std::uint64_t>(raw)));
                } else if (kind == IrArgKind::JUMP) {
                    const std::int64_t target = ip + decode_zigzag_i64(static_cast<std::uint64_t>(raw));
                    if (target < 0) {
                        throw CodecError(
                            CodecErrorKind::Parse,
                            op_line,
                            op_index,
                            "relative jump target " + std::to_string(target) + " cannot be negative"
                        );
                    }
                    ins.args.push_back(target);
                } else if (kind == IrArgKind::OPT_JUMP) {
                    if (raw == 0) {
                        ins.args.push_back(0);
                    } else {
                        const std::int64_t target = ip + decode_zigzag_i64(static_cast<std::uint64_t>(raw));
                        if (target <= 0) {
                            throw CodecError(
                                CodecErrorKind::Parse,
                                op_line,
                                op_index,
                                "relative TRY handler target " + std::to_string(target) + " must be positive"
                            );
                        }
                        ins.args.push_back(target);
                    }
                } else {
                    ins.args.push_back(raw);
                }
            }
        }
        prog.instrs.push_back(std::move(ins));
    }

    rebuild_program_tables(prog);
    return prog;
}

inline IrProgram decode_sp(std::string_view src) {
    std::vector<std::int64_t> values;
    const std::span<const std::uint8_t> bytes{
        reinterpret_cast<const std::uint8_t*>(src.data()), src.size()};
    if (!std_k::lex_sp_ascii(bytes, values)) {
        // Mirror `spacelang/lexer.py`: CRLF normalizes to LF; stray CR reports
        // `stray carriage return` before scanning other characters.
        std::size_t cr_line = 1;
        std::size_t cr_cp_idx = 0;
        for (std::size_t idx = 0; idx < src.size();) {
            if (src[idx] == '\r') {
                if (idx + 1 < src.size() && src[idx + 1] == '\n') {
                    idx += 2;
                    ++cr_line;
                    ++cr_cp_idx;
                } else {
                    throw CodecError(
                        CodecErrorKind::Lex,
                        static_cast<int>(cr_line),
                        static_cast<int>(cr_cp_idx),
                        "stray carriage return"
                    );
                }
            } else {
                std::uint32_t cp = 0;
                const std::size_t adv = decode_utf8_cp_at(src, idx, cp);
                if (cp == '\n') ++cr_line;
                idx += adv;
                ++cr_cp_idx;
            }
        }
        std::size_t line_no = 1;
        std::size_t cp_idx = 0;
        for (std::size_t idx = 0; idx < src.size();) {
            if (src[idx] == ' ') {
                ++idx;
                ++cp_idx;
            } else if (src[idx] == '\n') {
                ++idx;
                ++line_no;
                ++cp_idx;
            } else if (src[idx] == '\r' && idx + 1 < src.size() && src[idx + 1] == '\n') {
                idx += 2;
                ++line_no;
                ++cp_idx;
            } else {
                std::uint32_t cp = 0;
                (void)decode_utf8_cp_at(src, idx, cp);
                throw CodecError(
                    CodecErrorKind::Lex,
                    static_cast<int>(line_no),
                    static_cast<int>(cp_idx),
                    "invalid character: " + std::to_string(cp)
                );
            }
        }
        throw CodecError(CodecErrorKind::Lex, static_cast<int>(line_no), static_cast<int>(cp_idx), "invalid character in .sp source");
    }
    return decode_sp_tokens(values);
}

// ------------------------------------------------------------------ .sp v2 Encoder

inline std::vector<std::int64_t> encode_v2_instruction_tokens(const IrInstr& ins, std::int64_t ip) {
    const std::uint8_t op_id = static_cast<std::uint8_t>(ins.op);
    if (op_id >= 49) {
        throw CodecError(
            CodecErrorKind::Encoding,
            ins.line,
            static_cast<int>(ip),
            "unknown opcode " + std::to_string(op_id)
        );
    }
    const IrOpcodeMeta& meta = kIrOpcodeTable[op_id];

    if (ins.op == IrOp::PUSH_STR) {
        std::vector<std::uint32_t> cps;
        if (!validate_and_decode_utf8(ins.str_payload, &cps)) {
            throw CodecError(
                CodecErrorKind::Encoding,
                ins.line,
                static_cast<int>(ip),
                "invalid UTF-8 in PUSH_STR"
            );
        }
        if (cps.size() > SP_MAX_STRING_CHUNK) {
            throw CodecError(
                CodecErrorKind::Encoding,
                ins.line,
                static_cast<int>(ip),
                "PUSH_STR length exceeds " + std::to_string(SP_MAX_STRING_CHUNK)
            );
        }
        std::vector<std::int64_t> toks;
        toks.reserve(2 + ins.str_payload.size());
        toks.push_back(op_id);
        toks.push_back(static_cast<std::int64_t>(ins.str_payload.size()));
        for (unsigned char b : ins.str_payload) {
            toks.push_back(static_cast<std::int64_t>(b));
        }
        return toks;
    }

    if (ins.has_big_int) {
        throw CodecError(
            CodecErrorKind::Encoding,
            ins.line,
            static_cast<int>(ip),
            "PUSH_INT value is outside int64 range"
        );
    }
    if (ins.args.size() != meta.arity) {
        throw CodecError(
            CodecErrorKind::Encoding,
            ins.line,
            static_cast<int>(ip),
            std::string("invalid argument count for ") + meta.name
        );
    }

    std::vector<std::int64_t> toks;
    toks.reserve(1 + meta.arity);
    toks.push_back(op_id);
    for (std::uint8_t a = 0; a < meta.arity; ++a) {
        const std::int64_t arg = ins.args[a];
        const IrArgKind kind = meta.kinds[a];
        if (kind == IrArgKind::ZIGZAG_INT) {
            toks.push_back(static_cast<std::int64_t>(encode_zigzag_u64(arg)));
        } else if (kind == IrArgKind::JUMP) {
            if (arg < 0) {
                throw CodecError(
                    CodecErrorKind::Encoding,
                    ins.line,
                    static_cast<int>(ip),
                    "negative argument " + std::to_string(arg) + " not allowed"
                );
            }
            toks.push_back(static_cast<std::int64_t>(encode_zigzag_u64(arg - ip)));
        } else if (kind == IrArgKind::OPT_JUMP) {
            if (arg < 0) {
                throw CodecError(
                    CodecErrorKind::Encoding,
                    ins.line,
                    static_cast<int>(ip),
                    "negative argument " + std::to_string(arg) + " not allowed"
                );
            }
            if (arg == 0) {
                toks.push_back(0);
            } else {
                if (arg == ip) {
                    throw CodecError(
                        CodecErrorKind::Encoding,
                        ins.line,
                        static_cast<int>(ip),
                        "TRY handler target cannot equal TRY instruction index"
                    );
                }
                toks.push_back(static_cast<std::int64_t>(encode_zigzag_u64(arg - ip)));
            }
        } else {
            if (arg < 0) {
                throw CodecError(
                    CodecErrorKind::Encoding,
                    ins.line,
                    static_cast<int>(ip),
                    "negative argument " + std::to_string(arg) + " not allowed"
                );
            }
            toks.push_back(arg);
        }
    }
    return toks;
}

// Synthesize an arbitrary integer (including >MAX_LINE or BigInt) into PUSH_INT + OP instructions
// so every token stays within MAX_LINE (65535), matching `peephole._compress_source()`.
inline void emit_compressed_int(std::vector<IrInstr>& dst, const BigInt& value, int line) {
    constexpr std::int64_t kBase = 32767;  // zigzag(32767) == 65534 <= 65535
    std::int64_t small = 0;
    if (value.try_to_i64(small) && encode_zigzag_u64(small) <= static_cast<std::uint64_t>(SP_MAX_LINE)) {
        IrInstr ins;
        ins.op = IrOp::PUSH_INT;
        ins.args = {small};
        ins.line = line;
        dst.push_back(std::move(ins));
        return;
    }
    const bool neg = value.is_negative();
    BigInt mag = value.abs();
    std::vector<std::int64_t> digits;
    const BigInt base_bi = BigInt::from_i64(kBase);
    while (!mag.is_zero()) {
        auto [q, r] = BigInt::divmod_floor(mag, base_bi);
        std::int64_t rem_i64 = 0;
        r.try_to_i64(rem_i64);
        digits.push_back(rem_i64);
        mag = std::move(q);
    }
    auto push_i = [&](std::int64_t v) {
        IrInstr ins;
        ins.op = IrOp::PUSH_INT;
        ins.args = {v};
        ins.line = line;
        dst.push_back(std::move(ins));
    };
    auto emit_op = [&](std::int64_t binop_id) {
        IrInstr ins;
        ins.op = IrOp::OP;
        ins.args = {binop_id};
        ins.line = line;
        dst.push_back(std::move(ins));
    };
    if (neg) push_i(0);
    push_i(digits.back());
    for (std::size_t idx = digits.size() - 1; idx > 0; --idx) {
        push_i(kBase);
        emit_op(3);  // MUL
        if (digits[idx - 1] != 0) {
            push_i(digits[idx - 1]);
            emit_op(1);  // ADD
        }
    }
    if (neg) emit_op(2);  // SUB (0 - mag)
}

// Expand large PUSH_INT instructions (>MAX_LINE) while remapping all jump/TRY targets cleanly.
inline IrProgram compress_large_ints(const IrProgram& prog) {
    bool needs_compress = false;
    for (const auto& ins : prog.instrs) {
        if (ins.op == IrOp::PUSH_INT) {
            if (ins.has_big_int
                || (!ins.args.empty() && encode_zigzag_u64(ins.args[0]) > static_cast<std::uint64_t>(SP_MAX_LINE))) {
                needs_compress = true;
                break;
            }
        }
    }
    if (!needs_compress) return prog;

    IrProgram out;
    out.names = prog.names;
    out.name_order = prog.name_order;
    out.label_order = prog.label_order;
    std::vector<std::int64_t> old_to_new(prog.instrs.size() + 1, 0);
    for (std::size_t i = 0; i < prog.instrs.size(); ++i) {
        old_to_new[i] = static_cast<std::int64_t>(out.instrs.size());
        const auto& ins = prog.instrs[i];
        if (ins.op == IrOp::PUSH_INT
            && (ins.has_big_int
                || (!ins.args.empty() && encode_zigzag_u64(ins.args[0]) > static_cast<std::uint64_t>(SP_MAX_LINE)))) {
            const BigInt v = ins.has_big_int ? ins.big_int : BigInt::from_i64(ins.args[0]);
            emit_compressed_int(out.instrs, v, ins.line);
        } else {
            out.instrs.push_back(ins);
        }
    }
    old_to_new[prog.instrs.size()] = static_cast<std::int64_t>(out.instrs.size());

    for (auto& ins : out.instrs) {
        const auto& meta = kIrOpcodeTable[static_cast<std::uint8_t>(ins.op)];
        for (std::uint8_t a = 0; a < meta.arity && a < ins.args.size(); ++a) {
            if (meta.kinds[a] == IrArgKind::JUMP) {
                const std::int64_t tgt = ins.args[a];
                if (tgt >= 0 && static_cast<std::uint64_t>(tgt) < static_cast<std::uint64_t>(old_to_new.size())) {
                    ins.args[a] = old_to_new[static_cast<std::size_t>(tgt)];
                }
            } else if (meta.kinds[a] == IrArgKind::OPT_JUMP && ins.args[a] > 0) {
                const std::int64_t tgt = ins.args[a];
                if (static_cast<std::uint64_t>(tgt) < static_cast<std::uint64_t>(old_to_new.size())) {
                    ins.args[a] = old_to_new[static_cast<std::size_t>(tgt)];
                }
            }
        }
    }
    for (const auto& kv : prog.labels) {
        if (kv.second >= 0 && static_cast<std::uint64_t>(kv.second) < static_cast<std::uint64_t>(old_to_new.size())) {
            out.labels[kv.first] = old_to_new[static_cast<std::size_t>(kv.second)];
        }
    }
    for (auto& kv : out.label_order) {
        if (kv.second >= 0 && static_cast<std::uint64_t>(kv.second) < static_cast<std::uint64_t>(old_to_new.size())) {
            kv.second = old_to_new[static_cast<std::size_t>(kv.second)];
        }
    }
    rebuild_program_tables(out);
    return out;
}

inline std::vector<std::pair<std::string, std::int64_t>> ordered_names(const IrProgram& prog) {
    if (!prog.name_order.empty() || prog.names.empty()) {
        if (prog.name_order.size() >= prog.names.size()) return prog.name_order;
    }
    std::vector<std::pair<std::string, std::int64_t>> out;
    out.reserve(prog.names.size());
    for (const auto& kv : prog.names) out.emplace_back(kv.first, kv.second);
    return out;
}

inline std::vector<std::pair<std::string, std::int64_t>> ordered_labels(const IrProgram& prog) {
    if (!prog.label_order.empty() || prog.labels.empty()) {
        if (prog.label_order.size() >= prog.labels.size()) return prog.label_order;
    }
    std::vector<std::pair<std::string, std::int64_t>> out;
    out.reserve(prog.labels.size());
    for (const auto& kv : prog.labels) out.emplace_back(kv.first, kv.second);
    return out;
}

inline std::string encode_sp(const IrProgram& program, bool include_names = true, bool auto_compress = false) {
    IrProgram work = auto_compress ? compress_large_ints(program) : program;
    if (work.instrs.empty() || work.instrs.back().op != IrOp::HALT) {
        IrInstr halt;
        halt.op = IrOp::HALT;
        work.instrs.push_back(std::move(halt));
    }

    std::string out;
    auto emit_tok = [&](std::int64_t v, int err_line, int err_ip) {
        if (v < 0 || v > SP_MAX_LINE) {
            throw CodecError(
                CodecErrorKind::Encoding,
                err_line,
                err_ip,
                "token exceeds MAX_LINE (" + std::to_string(SP_MAX_LINE) + ")"
            );
        }
        out.append(static_cast<std::size_t>(v), ' ');
        out.push_back('\n');
    };

    emit_tok(SP_MAGIC_PREFIX, 0, 0);
    emit_tok(SP_FORMAT_VERSION, 0, 0);
    for (std::size_t ip = 0; ip < work.instrs.size(); ++ip) {
        const auto toks = encode_v2_instruction_tokens(work.instrs[ip], static_cast<std::int64_t>(ip));
        for (std::int64_t t : toks) emit_tok(t, work.instrs[ip].line, static_cast<int>(ip));
    }

    if (include_names && !work.names.empty()) {
        // Emit compact ASCII-escaped JSON matching Python `json.dumps(..., ensure_ascii=True, separators=(",", ":"))`.
        std::string name_json = "{";
        bool first = true;
        for (const auto& kv : ordered_names(work)) {
            if (!first) name_json.push_back(',');
            first = false;
            name_json.push_back('"');
            std::vector<std::uint32_t> cps;
            if (!validate_and_decode_utf8(kv.first, &cps)) {
                throw CodecError(
                    CodecErrorKind::Encoding,
                    0,
                    static_cast<int>(work.instrs.size()),
                    "invalid UTF-8 in name table"
                );
            }
            for (std::uint32_t cp : cps) {
                if (cp == '"') name_json += "\\\"";
                else if (cp == '\\') name_json += "\\\\";
                else if (cp == '\b') name_json += "\\b";
                else if (cp == '\f') name_json += "\\f";
                else if (cp == '\n') name_json += "\\n";
                else if (cp == '\r') name_json += "\\r";
                else if (cp == '\t') name_json += "\\t";
                else if (cp >= 0x20u && cp <= 0x7Eu) name_json.push_back(static_cast<char>(cp));
                else if (cp <= 0xFFFFu) {
                    char esc[8];
                    std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(cp));
                    name_json += esc;
                } else {
                    const std::uint32_t u = cp - 0x10000u;
                    const unsigned hi = 0xD800u + (u >> 10);
                    const unsigned lo = 0xDC00u + (u & 0x3FFu);
                    char esc[16];
                    std::snprintf(esc, sizeof(esc), "\\u%04x\\u%04x", hi, lo);
                    name_json += esc;
                }
            }
            name_json += "\":" + std::to_string(kv.second);
        }
        name_json.push_back('}');
        if (static_cast<std::int64_t>(name_json.size()) > SP_MAX_LINE) {
            throw CodecError(
                CodecErrorKind::Encoding,
                0,
                static_cast<int>(work.instrs.size()),
                "embedded name table exceeds " + std::to_string(SP_MAX_LINE) + " characters"
            );
        }
        const int end_ip = static_cast<int>(work.instrs.size());
        emit_tok(NAME_TABLE_MARKER, 0, end_ip);
        emit_tok(static_cast<std::int64_t>(name_json.size()), 0, end_ip);
        for (unsigned char ch : name_json) emit_tok(static_cast<std::int64_t>(ch), 0, end_ip);
    }
    return out;
}

// ------------------------------------------------------------------ .spasm Disassembler & Assembler

inline std::string format_spasm_string(const std::string& utf8) {
    std::vector<std::uint32_t> cps;
    if (!validate_and_decode_utf8(utf8, &cps)) {
        throw Error(ErrorKind::ValueError, "invalid UTF-8 string");
    }
    std::string out = "\"";
    for (std::uint32_t cp : cps) {
        if (cp == 0x5Cu) out += "\\\\";
        else if (cp == 0x22u) out += "\\\"";
        else if (cp == 0x0Au) out += "\\n";
        else if (cp == 0x0Du) out += "\\r";
        else if (cp == 0x09u) out += "\\t";
        else if (cp < 0x20u || cp == 0x7Fu || (cp >= 0x80u && cp <= 0x9Fu)) {
            char esc[8];
            std::snprintf(esc, sizeof(esc), "\\x%02x", static_cast<unsigned>(cp));
            out += esc;
        } else if (cp == 0x2028u || cp == 0x2029u || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            char esc[8];
            std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(cp));
            out += esc;
        } else {
            append_utf8_cp(out, cp);
        }
    }
    out.push_back('"');
    return out;
}

inline bool is_python_unicode_space(std::uint32_t cp) noexcept {
    return (cp >= 0x09u && cp <= 0x0Du) || cp == 0x20u
        || (cp >= 0x1Cu && cp <= 0x1Fu) || cp == 0x85u || cp == 0xA0u
        || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au)
        || cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu
        || cp == 0x205Fu || cp == 0x3000u;
}

inline void validate_spasm_symbol(const std::string& symbol, const char* kind) {
    if (symbol.empty()) {
        throw CodecError(CodecErrorKind::Value, std::string("invalid empty ") + kind + " in program table");
    }
    std::vector<std::uint32_t> cps;
    if (!validate_and_decode_utf8(symbol, &cps)) {
        throw CodecError(CodecErrorKind::Value, std::string("unsafe ") + kind + " cannot be represented in .spasm");
    }
    for (std::uint32_t cp : cps) {
        if (cp < 0x20u || cp == 0x7Fu || is_python_unicode_space(cp)
            || cp == '=' || cp == '"' || cp == '\'' || cp == ';' || cp == '#'
            || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            throw CodecError(
                CodecErrorKind::Value,
                std::string("unsafe ") + kind + " cannot be represented in .spasm"
            );
        }
    }
}

inline void append_token_decimal(std::string& out, bool& first, const std::string& token) {
    if (!first) out.push_back(',');
    first = false;
    out += token;
}

// Mirrors `spacelang.encoder.encode_v1_instruction` without imposing MAX_LINE so
// disassembler annotations stay byte-identical to the Python reference.
inline std::string format_spasm_spaces(const IrInstr& ins, std::int64_t ip) {
    const std::uint8_t op_id = static_cast<std::uint8_t>(ins.op);
    if (op_id >= 49) {
        throw CodecError(
            CodecErrorKind::Encoding,
            ins.line,
            static_cast<int>(ip),
            "unknown opcode " + std::to_string(op_id)
        );
    }
    const IrOpcodeMeta& meta = kIrOpcodeTable[op_id];
    std::string out;
    bool first = true;
    auto emit_u64 = [&](std::uint64_t v) {
        append_token_decimal(out, first, std::to_string(v));
    };
    auto emit_i64 = [&](std::int64_t v) {
        append_token_decimal(out, first, std::to_string(v));
    };

    if (ins.op == IrOp::PUSH_STR) {
        std::vector<std::uint32_t> cps;
        if (!validate_and_decode_utf8(ins.str_payload, &cps)) {
            throw CodecError(
                CodecErrorKind::Encoding,
                ins.line,
                static_cast<int>(ip),
                "invalid UTF-8 in PUSH_STR"
            );
        }
        if (cps.size() > SP_MAX_STRING_CHUNK) {
            throw CodecError(
                CodecErrorKind::Encoding,
                ins.line,
                static_cast<int>(ip),
                "PUSH_STR length exceeds " + std::to_string(SP_MAX_STRING_CHUNK)
            );
        }
        emit_u64(static_cast<std::uint64_t>(op_id));
        emit_u64(static_cast<std::uint64_t>(ins.str_payload.size()));
        for (unsigned char b : ins.str_payload) emit_u64(static_cast<std::uint64_t>(b));
        return out;
    }

    if (ins.has_big_int) {
        throw CodecError(
            CodecErrorKind::Encoding,
            ins.line,
            static_cast<int>(ip),
            "PUSH_INT value is outside int64 range"
        );
    }
    if (ins.args.size() != static_cast<std::size_t>(meta.arity)) {
        throw CodecError(
            CodecErrorKind::Encoding,
            ins.line,
            static_cast<int>(ip),
            std::string("invalid argument count for ") + meta.name
        );
    }
    emit_u64(static_cast<std::uint64_t>(op_id));
    for (std::uint8_t a = 0; a < meta.arity; ++a) {
        const std::int64_t arg = ins.args[a];
        const IrArgKind kind = meta.kinds[a];
        if (kind == IrArgKind::ZIGZAG_INT) {
            emit_u64(encode_zigzag_u64(arg));
        } else if (kind == IrArgKind::JUMP) {
            if (arg < 0) {
                throw CodecError(
                    CodecErrorKind::Encoding,
                    ins.line,
                    static_cast<int>(ip),
                    "negative argument " + std::to_string(arg) + " not allowed"
                );
            }
            emit_u64(encode_zigzag_u64(arg - ip));
        } else if (kind == IrArgKind::OPT_JUMP) {
            if (arg < 0) {
                throw CodecError(
                    CodecErrorKind::Encoding,
                    ins.line,
                    static_cast<int>(ip),
                    "negative argument " + std::to_string(arg) + " not allowed"
                );
            }
            if (arg == 0) {
                emit_i64(0);
            } else {
                if (arg == ip) {
                    throw CodecError(
                        CodecErrorKind::Encoding,
                        ins.line,
                        static_cast<int>(ip),
                        "TRY handler target cannot equal TRY instruction index"
                    );
                }
                emit_u64(encode_zigzag_u64(arg - ip));
            }
        } else {
            if (arg < 0) {
                throw CodecError(
                    CodecErrorKind::Encoding,
                    ins.line,
                    static_cast<int>(ip),
                    "negative argument " + std::to_string(arg) + " not allowed"
                );
            }
            emit_i64(arg);
        }
    }
    return out;
}

inline std::string disassemble_spasm(const IrProgram& prog, bool annotate = false) {
    const auto ordered = ordered_names(prog);
    for (const auto& kv : ordered) validate_spasm_symbol(kv.first, ".name");
    const auto ordered_lbls = ordered_labels(prog);
    for (const auto& kv : ordered_lbls) validate_spasm_symbol(kv.first, ".label");

    std::unordered_map<std::int64_t, std::string> rev_names;
    for (const auto& kv : ordered) rev_names[kv.second] = kv.first;
    std::unordered_map<std::int64_t, std::string> rev_labels;
    for (const auto& kv : ordered_lbls) rev_labels[kv.second] = kv.first;

    std::vector<std::pair<std::int64_t, std::string>> sorted_names;
    sorted_names.reserve(ordered.size());
    for (const auto& kv : ordered) sorted_names.emplace_back(kv.second, kv.first);
    std::stable_sort(
        sorted_names.begin(),
        sorted_names.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; }
    );

    std::string out;
    for (const auto& kv : sorted_names) {
        const auto nit = rev_names.find(kv.first);
        const std::string& rendered = (nit != rev_names.end()) ? nit->second : kv.second;
        out += ".name " + rendered + "=" + std::to_string(kv.first) + "\n";
    }
    for (std::size_t idx = 0; idx < prog.instrs.size(); ++idx) {
        const auto lit = rev_labels.find(static_cast<std::int64_t>(idx));
        if (lit != rev_labels.end()) {
            out += ".label " + lit->second + "\n";
        }
        const IrInstr& ins = prog.instrs[idx];
        const IrOpcodeMeta& meta = kIrOpcodeTable[static_cast<std::uint8_t>(ins.op)];
        out += meta.name;
        if (ins.op == IrOp::PUSH_STR) {
            out += " " + format_spasm_string(ins.str_payload);
        } else if (ins.has_big_int) {
            out += " " + ins.big_int.to_decimal_str();
        } else {
            for (std::uint8_t a = 0; a < meta.arity && a < ins.args.size(); ++a) {
                out.push_back(' ');
                const IrArgKind kind = meta.kinds[a];
                if (kind == IrArgKind::NAME) {
                    const auto nit = rev_names.find(ins.args[a]);
                    out += (nit != rev_names.end()) ? nit->second : std::to_string(ins.args[a]);
                } else if (kind == IrArgKind::JUMP) {
                    const auto l2 = rev_labels.find(ins.args[a]);
                    out += (l2 != rev_labels.end()) ? l2->second : std::to_string(ins.args[a]);
                } else {
                    out += std::to_string(ins.args[a]);
                }
            }
        }
        if (annotate) {
            out += " ; line=" + std::to_string(ins.line) + " spaces="
                + format_spasm_spaces(ins, static_cast<std::int64_t>(idx));
        }
        out.push_back('\n');
    }
    return out;
}

inline std::vector<std::string> split_spasm_tokens(std::string_view text, int line_no) {
    std::vector<std::string> tokens;
    const std::size_t n = text.size();
    std::size_t i = 0;
    while (i < n) {
        while (i < n) {
            std::uint32_t cp = 0;
            const std::size_t adv = decode_utf8_cp_at(text, i, cp);
            if (!is_python_unicode_space(cp)) break;
            i += adv;
        }
        if (i >= n || text[i] == '#' || text[i] == ';') break;
        if (text[i] == '"' || text[i] == '\'') {
            const char quote = text[i];
            const std::size_t start = i++;
            bool closed = false;
            while (i < n) {
                if (text[i] == '\\') {
                    if (i + 1 >= n) {
                        throw CodecError(CodecErrorKind::Parse, line_no, 0, "unterminated string literal");
                    }
                    i += 2;
                    continue;
                }
                if (text[i] == quote) {
                    ++i;
                    closed = true;
                    break;
                }
                ++i;
            }
            if (!closed) {
                throw CodecError(CodecErrorKind::Parse, line_no, 0, "unterminated string literal");
            }
            tokens.emplace_back(text.substr(start, i - start));
            continue;
        }
        const std::size_t start = i;
        while (i < n) {
            std::uint32_t cp = 0;
            const std::size_t adv = decode_utf8_cp_at(text, i, cp);
            if (is_python_unicode_space(cp) || text[i] == '#' || text[i] == ';') break;
            i += adv;
        }
        tokens.emplace_back(text.substr(start, i - start));
    }
    return tokens;
}

inline std::string parse_spasm_string_literal(std::string_view tok, int line_no) {
    if (tok.size() < 2 || tok.front() != tok.back() || (tok.front() != '"' && tok.front() != '\'')) {
        throw CodecError(CodecErrorKind::Parse, line_no, 0, "invalid string literal: " + std::string(tok));
    }
    const std::string_view val = tok.substr(1, tok.size() - 2);
    auto hex_d = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    auto read_hex = [&](std::size_t pos, std::size_t count, const char* esc_name) -> std::uint32_t {
        if (pos + count > val.size()) {
            throw CodecError(
                CodecErrorKind::Parse,
                line_no,
                0,
                std::string("invalid ") + esc_name + " escape in string literal: " + std::string(tok)
            );
        }
        std::uint32_t v = 0;
        for (std::size_t k = 0; k < count; ++k) {
            const int d = hex_d(val[pos + k]);
            if (d < 0) {
                throw CodecError(
                    CodecErrorKind::Parse,
                    line_no,
                    0,
                    std::string("invalid ") + esc_name + " escape in string literal: " + std::string(tok)
                );
            }
            v = (v << 4) | static_cast<std::uint32_t>(d);
        }
        return v;
    };

    std::string out;
    out.reserve(val.size());
    std::size_t i = 0;
    while (i < val.size()) {
        if (val[i] != '\\') {
            out.push_back(val[i++]);
            continue;
        }
        if (i + 1 >= val.size()) {
            throw CodecError(
                CodecErrorKind::Parse,
                line_no,
                0,
                "unterminated escape in string literal: " + std::string(tok)
            );
        }
        const char e = val[i + 1];
        if (e == 'n') { out.push_back('\n'); i += 2; }
        else if (e == 'r') { out.push_back('\r'); i += 2; }
        else if (e == 't') { out.push_back('\t'); i += 2; }
        else if (e == '\\') { out.push_back('\\'); i += 2; }
        else if (e == '"' || e == '\'') { out.push_back(e); i += 2; }
        else if (e == 'x') { append_utf8_cp(out, read_hex(i + 2, 2, "\\x")); i += 4; }
        else if (e == 'u') {
            const std::uint32_t cp = read_hex(i + 2, 4, "\\u");
            if (cp >= 0xD800u && cp <= 0xDFFFu) {
                throw CodecError(
                    CodecErrorKind::Parse,
                    line_no,
                    0,
                    "invalid Unicode scalar value in \\u escape: " + std::string(tok)
                );
            }
            append_utf8_cp(out, cp);
            i += 6;
        } else if (e == 'U') {
            const std::uint32_t cp = read_hex(i + 2, 8, "\\U");
            if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
                throw CodecError(
                    CodecErrorKind::Parse,
                    line_no,
                    0,
                    "invalid Unicode scalar value in \\U escape: " + std::string(tok)
                );
            }
            append_utf8_cp(out, cp);
            i += 10;
        } else { out.push_back(e); i += 2; }
    }
    return out;
}

inline int extract_annotated_line(std::string_view raw, int fallback) {
    const std::size_t n = raw.size();
    auto skip_ws = [&](std::size_t& p) -> bool {
        const std::size_t start = p;
        while (p < n) {
            std::uint32_t cp = 0;
            const std::size_t adv = decode_utf8_cp_at(raw, p, cp);
            if (!is_python_unicode_space(cp)) break;
            p += adv;
        }
        return p > start;
    };
    for (std::size_t semi = 0; semi < n; ++semi) {
        if (raw[semi] != ';') continue;
        std::size_t p = semi + 1;
        skip_ws(p);
        if (raw.substr(p, 5) != "line=") continue;
        p += 5;
        const std::size_t d_start = p;
        while (p < n && std::isdigit(static_cast<unsigned char>(raw[p]))) ++p;
        if (p == d_start) continue;
        std::int64_t val = 0;
        bool overflowed = false;
        for (std::size_t k = d_start; k < p; ++k) {
            const int d = raw[k] - '0';
            if (val > (std::numeric_limits<int>::max() - d) / 10) {
                overflowed = true;
                break;
            }
            val = val * 10 + d;
        }
        if (!skip_ws(p)) continue;
        if (raw.substr(p, 7) != "spaces=") continue;
        p += 7;
        const std::size_t sp_start = p;
        while (p < n && ((raw[p] >= '0' && raw[p] <= '9') || raw[p] == ',')) ++p;
        if (p == sp_start) continue;
        skip_ws(p);
        if (p != n) continue;
        // Match the unified Python/Wasm/C++ 32-bit signed annotation line
        // contract: oversized line= values fall back to the source line.
        return overflowed ? fallback : static_cast<int>(val);
    }
    return fallback;
}

inline IrProgram assemble_spasm(std::string_view src) {
    static const std::unordered_map<std::string, IrOp> kByName = [] {
        std::unordered_map<std::string, IrOp> m;
        for (const auto& meta : kIrOpcodeTable) m[meta.name] = meta.op;
        return m;
    }();
    static const std::unordered_set<std::string> kV0Only = {
        "LOAD_ARG", "CALL", "CALL_KW", "SETUP_WITH", "MAKE_CLOSURE_SIG",
        "MAKE_CLOSURE_KWONLY", "MAKE_CLOSURE_ARGS", "MAKE_CLOSURE_POSONLY",
    };
    static const std::unordered_set<std::int64_t> kV0BuiltinIds = {
        1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008,
        2000, 2001, 3000, 4000, 5000,
    };

    const std::vector<std::string_view> lines = split_python_lines(src);

    IrProgram prog;
    std::unordered_set<std::int64_t> used_name_ids;
    std::int64_t max_name_id = -1;

    // Pass 1: collect explicit `.name NAME=ID` directives.
    for (std::size_t idx = 0; idx < lines.size(); ++idx) {
        const int line_no = static_cast<int>(idx + 1);
        const auto toks = split_spasm_tokens(lines[idx], line_no);
        if (toks.empty()) continue;
        std::string head = toks[0];
        for (char& c : head) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (head != ".name") continue;
        const std::size_t eq = toks.size() == 2 ? toks[1].find('=') : std::string::npos;
        if (toks.size() != 2 || eq == std::string::npos || eq == 0 || eq + 1 >= toks[1].size()) {
            throw CodecError(CodecErrorKind::Parse, line_no, 0, "invalid .name syntax; expected .name NAME=ID");
        }
        const std::string nm = toks[1].substr(0, eq);
        const std::string raw_id = toks[1].substr(eq + 1);
        BigInt id_bi;
        try {
            id_bi = BigInt::from_string(raw_id, 0);
        } catch (const Error&) {
            throw CodecError(CodecErrorKind::Parse, line_no, 0, "invalid integer literal: " + raw_id);
        }
        std::int64_t id = -1;
        if (id_bi.is_negative()) {
            throw CodecError(CodecErrorKind::Parse, line_no, 0, "duplicate or negative .name entry");
        }
        if (!id_bi.try_to_i64(id)) {
            throw NameIdOverflowError(line_no, 0, ".name id exceeds int64 range");
        }
        if (prog.names.contains(nm) || used_name_ids.contains(id)) {
            throw CodecError(CodecErrorKind::Parse, line_no, 0, "duplicate or negative .name entry");
        }
        prog.names[nm] = id;
        prog.name_order.emplace_back(nm, id);
        used_name_ids.insert(id);
        if (id > max_name_id) max_name_id = id;
    }

    auto register_name = [&](const std::string& nm, int line_no, int ip) -> std::int64_t {
        const auto it = prog.names.find(nm);
        if (it != prog.names.end()) return it->second;
        if (max_name_id == std::numeric_limits<std::int64_t>::max()) {
            throw NameIdOverflowError(line_no, ip, ".name id exceeds int64 range");
        }
        const std::int64_t nid = ++max_name_id;
        prog.names[nm] = nid;
        prog.name_order.emplace_back(nm, nid);
        used_name_ids.insert(nid);
        return nid;
    };

    struct RawInstr {
        IrOp op;
        std::vector<std::string> raw_args;
        std::string str_payload;
        bool has_str = false;
        int source_line = 0;
        int raw_line = 0;
    };
    std::vector<RawInstr> parsed;
    std::vector<std::pair<std::size_t, int>> enddefs;

    // Pass 2: parse directives and instructions.
    for (std::size_t idx = 0; idx < lines.size(); ++idx) {
        const int line_no = static_cast<int>(idx + 1);
        const int src_line = extract_annotated_line(lines[idx], line_no);
        const auto toks = split_spasm_tokens(lines[idx], line_no);
        if (toks.empty()) continue;

        std::string low = toks[0];
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low == ".name") continue;
        if (low == ".label") {
            if (toks.size() != 2) {
                throw CodecError(CodecErrorKind::Parse, line_no, 0, "invalid label syntax");
            }
            if (prog.labels.contains(toks[1])) {
                throw CodecError(
                    CodecErrorKind::Parse,
                    line_no,
                    static_cast<int>(parsed.size()),
                    "duplicate label: " + toks[1]
                );
            }
            const std::int64_t label_ip = static_cast<std::int64_t>(parsed.size());
            prog.labels[toks[1]] = label_ip;
            prog.label_order.emplace_back(toks[1], label_ip);
            continue;
        }
        if (low == ".enddef") {
            if (toks.size() != 1) {
                throw CodecError(
                    CodecErrorKind::Parse,
                    line_no,
                    static_cast<int>(parsed.size()),
                    "invalid .enddef syntax"
                );
            }
            enddefs.emplace_back(parsed.size(), line_no);
            continue;
        }

        std::string mnem = toks[0];
        for (char& c : mnem) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        if (kV0Only.contains(mnem)) {
            throw LegacyV0Signal("legacy v0 mnemonic " + mnem + " requires compat_v0 fallback");
        }
        const auto op_it = kByName.find(mnem);
        if (op_it == kByName.end()) {
            throw CodecError(CodecErrorKind::Parse, line_no, 0, "unknown mnemonic: " + mnem);
        }
        const IrOp op = op_it->second;
        const IrOpcodeMeta& meta = kIrOpcodeTable[static_cast<std::uint8_t>(op)];
        RawInstr ri;
        ri.op = op;
        ri.source_line = src_line;
        ri.raw_line = line_no;

        if (op == IrOp::PUSH_STR) {
            if (toks.size() < 2) {
                throw CodecError(CodecErrorKind::Parse, line_no, 0, "PUSH_STR requires a string literal");
            }
            for (std::size_t t = 1; t < toks.size(); ++t) {
                const auto& tok = toks[t];
                if (tok.size() >= 2 && (tok.front() == '"' || tok.front() == '\'') && tok.back() == tok.front()) {
                    ri.str_payload += parse_spasm_string_literal(tok, line_no);
                    ri.has_str = true;
                } else {
                    BigInt cp_bi;
                    try {
                        cp_bi = BigInt::from_string(tok, 0);
                    } catch (const Error&) {
                        throw CodecError(CodecErrorKind::Parse, line_no, 0, "invalid codepoint in PUSH_STR: " + tok);
                    }
                    std::int64_t cp = -1;
                    if (!cp_bi.try_to_i64(cp) || cp < 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
                        throw CodecError(CodecErrorKind::Parse, line_no, 0, "invalid Unicode scalar value in PUSH_STR");
                    }
                    append_utf8_cp(ri.str_payload, static_cast<std::uint32_t>(cp));
                }
            }
        } else {
            if (op == IrOp::INDEX && toks.size() == 2) {
                throw LegacyV0Signal("legacy v0 1-arg INDEX requires compat_v0 fallback");
            }
            if (op == IrOp::MAKE_CLOSURE && toks.size() == 4) {
                throw LegacyV0Signal("legacy v0 3-arg MAKE_CLOSURE requires compat_v0 fallback");
            }
            if (toks.size() - 1 != meta.arity) {
                throw CodecError(CodecErrorKind::Parse, line_no, 0, "invalid argument count for " + mnem);
            }
            for (std::size_t t = 1; t < toks.size(); ++t) {
                const auto& tok = toks[t];
                if (tok.size() >= 2 && (tok.front() == '"' || tok.front() == '\'') && tok.back() == tok.front()) {
                    throw CodecError(CodecErrorKind::Parse, line_no, 0, "string literal allowed only for PUSH_STR");
                }
                ri.raw_args.push_back(tok);
            }
        }
        parsed.push_back(std::move(ri));
    }

    // Pass 3: resolve labels, names, and integer/BigInt arguments.
    prog.instrs.reserve(parsed.size());
    for (std::size_t ip = 0; ip < parsed.size(); ++ip) {
        const auto& ri = parsed[ip];
        const IrOpcodeMeta& meta = kIrOpcodeTable[static_cast<std::uint8_t>(ri.op)];
        IrInstr ins;
        ins.op = ri.op;
        ins.line = ri.source_line;
        if (ri.op == IrOp::PUSH_STR) {
            ins.str_payload = ri.str_payload;
        } else {
            ins.args.reserve(ri.raw_args.size());
            for (std::size_t a = 0; a < ri.raw_args.size(); ++a) {
                const std::string& tok = ri.raw_args[a];
                const IrArgKind kind = meta.kinds[a];
                bool is_int = false;
                BigInt bi;
                try {
                    bi = BigInt::from_string(tok, 0);
                    is_int = true;
                } catch (const Error&) {
                    is_int = false;
                }
                if (is_int) {
                    std::int64_t i64 = 0;
                    if (ri.op == IrOp::PUSH_INT && !bi.try_to_i64(i64)) {
                        ins.big_int = std::move(bi);
                        ins.has_big_int = true;
                        ins.args.push_back(0);
                    } else {
                        if (!bi.try_to_i64(i64)) {
                            if (kind == IrArgKind::NAME && !bi.is_negative()) {
                                throw NameIdOverflowError(
                                    ri.source_line,
                                    static_cast<int>(ip),
                                    ".name id exceeds int64 range"
                                );
                            }
                            throw CodecError(
                                CodecErrorKind::Parse,
                                ri.source_line,
                                static_cast<int>(ip),
                                "argument exceeds int64"
                            );
                        }
                        if (i64 < 0 && ri.op != IrOp::PUSH_INT) {
                            throw CodecError(
                                CodecErrorKind::Parse,
                                ri.source_line,
                                static_cast<int>(ip),
                                "negative argument " + std::to_string(i64) + " not allowed for " + meta.name
                            );
                        }
                        if (ri.op == IrOp::DEF && a == 0 && i64 >= 10000) {
                            throw LegacyV0Signal("legacy v0 DEF func_id >= 10000 requires compat_v0 fallback");
                        }
                        if (ri.op == IrOp::CALL_BUILTIN_EX && a == 0 && kV0BuiltinIds.contains(i64)) {
                            throw LegacyV0Signal("legacy v0 CALL_BUILTIN_EX builtin id requires compat_v0 fallback");
                        }
                        ins.args.push_back(i64);
                    }
                } else if (kind == IrArgKind::NAME) {
                    ins.args.push_back(register_name(tok, ri.source_line, static_cast<int>(ip)));
                } else {
                    const auto lit = prog.labels.find(tok);
                    if (lit == prog.labels.end()) {
                        throw CodecError(
                            CodecErrorKind::Parse,
                            ri.source_line,
                            static_cast<int>(ip),
                            "undefined label: " + tok
                        );
                    }
                    ins.args.push_back(lit->second);
                }
            }
        }
        prog.instrs.push_back(std::move(ins));
    }

    // Validate `.enddef` positions identically to `spacelang/asm.py`.
    if (!enddefs.empty()) {
        std::vector<std::size_t> defs;
        for (std::size_t i = 0; i < prog.instrs.size(); ++i) {
            if (prog.instrs[i].op == IrOp::DEF) defs.push_back(i);
        }
        std::unordered_set<std::size_t> valid_ends;
        for (std::size_t p = 0; p < defs.size(); ++p) {
            const std::size_t next_def = (p + 1 < defs.size()) ? defs[p + 1] : prog.instrs.size();
            std::size_t end_ip = next_def;
            for (std::size_t i = defs[p] + 1; i < next_def; ++i) {
                if (prog.instrs[i].op == IrOp::HALT) { end_ip = i; break; }
            }
            valid_ends.insert(end_ip);
        }
        std::unordered_set<std::size_t> seen;
        for (const auto& [marker_ip, ln] : enddefs) {
            if (!valid_ends.contains(marker_ip) || seen.contains(marker_ip)) {
                throw CodecError(
                    CodecErrorKind::Parse,
                    ln,
                    static_cast<int>(marker_ip),
                    ".enddef does not match a DEF boundary"
                );
            }
            seen.insert(marker_ip);
        }
    }

    if (!prog.instrs.empty() && prog.instrs.back().op != IrOp::HALT) {
        IrInstr halt;
        halt.op = IrOp::HALT;
        prog.instrs.push_back(std::move(halt));
    }
    rebuild_program_tables(prog);
    return prog;
}

inline std::string rstrip_python_whitespace(std::string_view s) {
    std::size_t last_end = 0;
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        std::uint32_t cp = 0;
        const std::size_t adv = decode_utf8_cp_at(s, i, cp);
        if (!is_python_unicode_space(cp)) last_end = i + adv;
        i += adv;
    }
    return std::string(s.substr(0, last_end));
}

inline std::string strip_spasm_annotations(std::string_view src) {
    std::string out;
    bool first = true;
    for (const auto raw : split_python_lines(src)) {
        char quote = 0;
        bool escaped = false;
        std::size_t cut = raw.size();
        for (std::size_t i = 0; i < raw.size(); ++i) {
            const char ch = raw[i];
            if (quote != 0) {
                if (escaped) {
                    escaped = false;
                } else if (ch == '\\') {
                    escaped = true;
                } else if (ch == quote) {
                    quote = 0;
                }
            } else if (ch == '"' || ch == '\'') {
                quote = ch;
            } else if (ch == ';') {
                cut = i;
                break;
            }
        }
        std::string trimmed = rstrip_python_whitespace(raw.substr(0, cut));
        if (!trimmed.empty()) {
            if (!first) out.push_back('\n');
            first = false;
            out += trimmed;
        }
    }
    return out;
}

inline std::string annotate_spasm(std::string_view src) {
    return disassemble_spasm(assemble_spasm(src), true);
}

}  // namespace sp
