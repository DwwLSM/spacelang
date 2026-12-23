#pragma once

// =============================================================================
// Core Utility: csrc/sp_json.hpp  (Zero-Dependency JSON Writer & Name-Table Parser)
//
// Provides fast UTF-8 JSON serialization for SpaceLang's standalone/Wasm VM
// responses (`run`, `trace`, `convert`, `annotate`) and strict parsing of
// embedded `.sp` name tables (`{"name": id, ...}`).
// =============================================================================

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sp_bigint.hpp"

namespace sp {

class JsonWriter {
public:
    std::string buf;

    explicit JsonWriter(std::size_t reserve_bytes = 256) { buf.reserve(reserve_bytes); }

    void raw(std::string_view s) { buf.append(s.data(), s.size()); }
    void ch(char c) { buf.push_back(c); }

    void null_val() { raw("null"); }
    void bool_val(bool v) { raw(v ? "true" : "false"); }

    void int_val(std::int64_t v) { buf += std::to_string(v); }
    void uint_val(std::uint64_t v) { buf += std::to_string(v); }

    void double_val(double v) {
        if (!std::isfinite(v)) {
            null_val();
            return;
        }
        char tmp[64];
        std::snprintf(tmp, sizeof(tmp), "%.6g", v);
        buf += tmp;
    }

    void str_val(std::string_view s) {
        buf.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  raw("\\\""); break;
                case '\\': raw("\\\\"); break;
                case '\b': raw("\\b"); break;
                case '\f': raw("\\f"); break;
                case '\n': raw("\\n"); break;
                case '\r': raw("\\r"); break;
                case '\t': raw("\\t"); break;
                default:
                    if (c < 0x20u) {
                        char esc[8];
                        std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(c));
                        buf += esc;
                    } else {
                        buf.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        buf.push_back('"');
    }

    void key(std::string_view k) {
        str_val(k);
        buf.push_back(':');
    }

    void key_sep(std::string_view k) {
        buf.push_back(',');
        key(k);
    }

    std::string take() { return std::move(buf); }
};

// Strict flat JSON object parser for SpaceLang embedded name tables: `{"x":0,"y":1}`.
inline std::map<std::string, std::int64_t> parse_name_table_json(
    std::string_view src,
    std::vector<std::pair<std::string, std::int64_t>>* out_order = nullptr
) {
    std::size_t i = 0;
    const std::size_t n = src.size();
    auto skip_ws = [&]() {
        while (i < n && (src[i] == ' ' || src[i] == '\t' || src[i] == '\r' || src[i] == '\n')) ++i;
    };
    auto fail = [](const std::string& msg) -> void {
        throw Error(ErrorKind::ValueError, "invalid embedded name table: " + msg);
    };
    auto append_utf8 = [](std::string& out, std::uint32_t cp) {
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
    };
    auto hex_digit = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    auto parse_hex4 = [&]() -> std::uint32_t {
        if (i + 4 > n) fail("truncated \\u escape");
        std::uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const int d = hex_digit(src[i++]);
            if (d < 0) fail("invalid hex digit in \\u escape");
            v = (v << 4) | static_cast<std::uint32_t>(d);
        }
        return v;
    };
    auto parse_str = [&]() -> std::string {
        skip_ws();
        if (i >= n || src[i] != '"') fail("expected string key");
        ++i;
        std::string out;
        while (i < n) {
            const char c = src[i++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20u) fail("unescaped control character");
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i >= n) fail("unterminated escape");
            const char e = src[i++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp = parse_hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (i + 2 > n || src[i] != '\\' || src[i + 1] != 'u') fail("lone high surrogate");
                        i += 2;
                        const std::uint32_t lo = parse_hex4();
                        if (lo < 0xDC00u || lo > 0xDFFFu) fail("invalid low surrogate");
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        fail("lone low surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unknown escape");
            }
        }
        fail("unterminated string");
        return {};
    };
    auto parse_nonneg_int = [&]() -> std::int64_t {
        skip_ws();
        if (i >= n || !std::isdigit(static_cast<unsigned char>(src[i]))) {
            fail("expected non-negative integer id");
        }
        std::int64_t v = 0;
        if (src[i] == '0') {
            ++i;
            if (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) {
                fail("leading zero in JSON integer");
            }
            return 0;
        }
        while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) {
            const int d = src[i++] - '0';
            if (v > (std::numeric_limits<std::int64_t>::max() - d) / 10) {
                fail("integer id overflow");
            }
            v = v * 10 + d;
        }
        return v;
    };

    skip_ws();
    if (i >= n || src[i] != '{') fail("name table must be an object");
    ++i;
    std::map<std::string, std::int64_t> out;
    std::map<std::int64_t, std::string> seen_ids;
    skip_ws();
    if (i < n && src[i] == '}') {
        ++i;
    } else {
        while (true) {
            std::string k = parse_str();
            skip_ws();
            if (i >= n || src[i] != ':') fail("expected ':'");
            ++i;
            const std::int64_t id = parse_nonneg_int();
            if (out.contains(k) || seen_ids.contains(id)) {
                fail("duplicate name or id in name table");
            }
            out[k] = id;
            seen_ids[id] = k;
            if (out_order != nullptr) out_order->emplace_back(k, id);
            skip_ws();
            if (i < n && src[i] == ',') {
                ++i;
                continue;
            }
            if (i < n && src[i] == '}') {
                ++i;
                break;
            }
            fail("expected ',' or '}'");
        }
    }
    skip_ws();
    if (i != n) fail("trailing data after name table JSON");
    return out;
}

}  // namespace sp
