// spvm.cpp -- a standalone SpaceLang program runner with no Python dependency.
//
//   spvm.exe PROGRAM.sp [ARG ...]
//
// It reads a compiled .sp file (whitespace token stream), decodes it into
// instructions, and executes them on a native stack machine.  Values are a
// tagged union with heap objects for strings, lists, tuples, dicts, sets,
// closures, cells, iterators and ranges, so no CPython is involved anywhere.
//
// Scope: the instruction set that spacelang/pyfront.py can emit, minus the
// exception opcodes (TRY/END_TRY/RAISE/SETUP_WITH), which the Python frontend
// cannot produce.  Builtins and container methods cover the documented subset;
// anything missing fails with a clear message instead of misbehaving.
//
// This file is deliberately self-contained: one translation unit, standard
// library only, so `g++ -O2 spvm.cpp -o spvm.exe` needs no build system.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct Error : std::runtime_error {
    explicit Error(const std::string& message) : std::runtime_error(message) {}
};

enum class Tag { Nil, Bool, Int, Float, Str, List, Tuple, Dict, Set, Func, Cell, Iter, Range, Slice, File };

struct Obj;
using ObjPtr = std::shared_ptr<Obj>;

struct Value {
    Tag tag = Tag::Nil;
    bool b = false;
    long long i = 0;
    double f = 0.0;
    ObjPtr obj;
};

struct Obj {
    Tag tag;
    explicit Obj(Tag t) : tag(t) {}
    virtual ~Obj() {}
};

struct StrObj : Obj {
    std::string text;
    explicit StrObj(std::string value) : Obj(Tag::Str), text(std::move(value)) {}
};

struct ListObj : Obj {
    std::vector<Value> items;
    ListObj() : Obj(Tag::List) {}
};

struct TupleObj : Obj {
    std::vector<Value> items;
    TupleObj() : Obj(Tag::Tuple) {}
};

struct DictObj : Obj {
    // Insertion ordered, like a Python dict.  Small dicts make linear lookup fine.
    std::vector<std::pair<Value, Value>> items;
    DictObj() : Obj(Tag::Dict) {}
};

struct SetObj : Obj {
    std::vector<Value> items;
    SetObj() : Obj(Tag::Set) {}
};

struct FuncObj : Obj {
    long long func_id = 0;
    std::vector<Value> cells;
    std::vector<std::string> params;          // parameter names, in order
    std::map<std::string, Value> defaults;    // name -> default value
    long long positional_count = -1;          // -1 marks a legacy closure
    long long positional_only_count = 0;
    std::string vararg_name;
    std::string kwarg_name;
    long long legacy_arg_count = 0;
    FuncObj() : Obj(Tag::Func) {}
};

struct CellObj : Obj {
    Value value;
    bool initialized = false;
    CellObj() : Obj(Tag::Cell) {}
};

struct IterObj : Obj {
    std::vector<Value> items;
    std::size_t position = 0;
    IterObj() : Obj(Tag::Iter) {}
};

struct RangeObj : Obj {
    long long start = 0;
    long long stop = 0;
    long long step = 1;
    RangeObj() : Obj(Tag::Range) {}
};

struct SliceObj : Obj {
    Value lower;
    Value upper;
    Value step;
    SliceObj() : Obj(Tag::Slice) {}
};

struct FileObj : Obj {
    std::FILE* handle = nullptr;
    bool closed = false;
    FileObj() : Obj(Tag::File) {}
    ~FileObj() override {
        if (handle != nullptr) {
            std::fclose(handle);
        }
    }
};

// ---------------------------------------------------------------- constructors
Value make_nil() { return Value(); }

Value make_bool(bool value) {
    Value result;
    result.tag = Tag::Bool;
    result.b = value;
    return result;
}

Value make_int(long long value) {
    Value result;
    result.tag = Tag::Int;
    result.i = value;
    return result;
}

Value make_float(double value) {
    Value result;
    result.tag = Tag::Float;
    result.f = value;
    return result;
}

Value make_str(std::string value) {
    Value result;
    result.tag = Tag::Str;
    result.obj = std::make_shared<StrObj>(std::move(value));
    return result;
}

Value make_list(std::vector<Value> items) {
    auto container = std::make_shared<ListObj>();
    container->items = std::move(items);
    Value result;
    result.tag = Tag::List;
    result.obj = container;
    return result;
}

Value make_tuple(std::vector<Value> items) {
    auto container = std::make_shared<TupleObj>();
    container->items = std::move(items);
    Value result;
    result.tag = Tag::Tuple;
    result.obj = container;
    return result;
}

Value make_dict() {
    Value result;
    result.tag = Tag::Dict;
    result.obj = std::make_shared<DictObj>();
    return result;
}

Value make_set() {
    Value result;
    result.tag = Tag::Set;
    result.obj = std::make_shared<SetObj>();
    return result;
}

Value make_range(long long start, long long stop, long long step) {
    Value result;
    result.tag = Tag::Range;
    auto range = std::make_shared<RangeObj>();
    range->start = start;
    range->stop = stop;
    range->step = step;
    result.obj = range;
    return result;
}

// ------------------------------------------------------------ checked accessors
template <typename T>
T& require_obj(const Value& value, Tag expected, const char* type_name) {
    if (value.tag != expected || value.obj == nullptr || value.obj->tag != expected) {
        throw Error(std::string("expected ") + type_name);
    }
    return *static_cast<T*>(value.obj.get());
}

StrObj& as_str(const Value& value) { return require_obj<StrObj>(value, Tag::Str, "str"); }
ListObj& as_list(const Value& value) { return require_obj<ListObj>(value, Tag::List, "list"); }
TupleObj& as_tuple(const Value& value) { return require_obj<TupleObj>(value, Tag::Tuple, "tuple"); }
DictObj& as_dict(const Value& value) { return require_obj<DictObj>(value, Tag::Dict, "dict"); }
SetObj& as_set(const Value& value) { return require_obj<SetObj>(value, Tag::Set, "set"); }
FuncObj& as_func(const Value& value) { return require_obj<FuncObj>(value, Tag::Func, "function"); }
CellObj& as_cell(const Value& value) { return require_obj<CellObj>(value, Tag::Cell, "cell"); }
IterObj& as_iter(const Value& value) { return require_obj<IterObj>(value, Tag::Iter, "iterator"); }
RangeObj& as_range(const Value& value) { return require_obj<RangeObj>(value, Tag::Range, "range"); }
SliceObj& as_slice(const Value& value) { return require_obj<SliceObj>(value, Tag::Slice, "slice"); }
FileObj& as_file(const Value& value) { return require_obj<FileObj>(value, Tag::File, "file"); }

long long require_int_id(const Value& value, const char* context) {
    if (value.tag != Tag::Int) {
        throw Error(std::string("expected integer name id in ") + context);
    }
    return value.i;
}

long long checked_add(long long left, long long right) {
    constexpr long long kMax = std::numeric_limits<long long>::max();
    constexpr long long kMin = std::numeric_limits<long long>::min();
    if (right > 0 && left > kMax - right) {
        throw Error("integer overflow");
    }
    if (right < 0 && left < kMin - right) {
        throw Error("integer overflow");
    }
    return left + right;
}

long long checked_sub(long long left, long long right) {
    constexpr long long kMax = std::numeric_limits<long long>::max();
    constexpr long long kMin = std::numeric_limits<long long>::min();
    if (right < 0 && left > kMax + right) {
        throw Error("integer overflow");
    }
    if (right > 0 && left < kMin + right) {
        throw Error("integer overflow");
    }
    return left - right;
}

long long checked_mul(long long left, long long right) {
    constexpr long long kMax = std::numeric_limits<long long>::max();
    constexpr long long kMin = std::numeric_limits<long long>::min();
    if (left == 0 || right == 0) {
        return 0;
    }
    if ((left == -1 && right == kMin) || (right == -1 && left == kMin)) {
        throw Error("integer overflow");
    }
    if (left > 0) {
        if (right > 0 && left > kMax / right) throw Error("integer overflow");
        if (right < 0 && right < kMin / left) throw Error("integer overflow");
    } else {
        if (right > 0 && left < kMin / right) throw Error("integer overflow");
        if (right < 0 && left < kMax / right) throw Error("integer overflow");
    }
    return left * right;
}

// Python's floor division and modulo have the sign of the divisor.
long long floor_div(long long left, long long right) {
    if (left == std::numeric_limits<long long>::min() && right == -1) {
        throw Error("integer overflow");
    }
    long long quotient = left / right;
    if ((left % right != 0) && ((left < 0) != (right < 0))) {
        --quotient;
    }
    return quotient;
}

long long floor_mod(long long left, long long right) {
    if (left == std::numeric_limits<long long>::min() && right == -1) {
        return 0;
    }
    long long result = left % right;
    if (result != 0 && ((result < 0) != (right < 0))) {
        result += right;
    }
    return result;
}

bool is_number(const Value& value) {
    return value.tag == Tag::Int || value.tag == Tag::Float || value.tag == Tag::Bool;
}

double as_double(const Value& value) {
    switch (value.tag) {
        case Tag::Int: return static_cast<double>(value.i);
        case Tag::Float: return value.f;
        case Tag::Bool: return value.b ? 1.0 : 0.0;
        default: throw Error("expected a number");
    }
}

long long double_to_int_checked(double value) {
    if (!std::isfinite(value)) {
        throw Error("cannot convert non-finite float to int");
    }
    const double truncated = std::trunc(value);
    // -2^63 and +2^63 are exact in IEEE-754 double.
    constexpr double kMinDouble = -9223372036854775808.0;
    constexpr double kMaxExclusive = 9223372036854775808.0;
    if (truncated < kMinDouble || truncated >= kMaxExclusive) {
        throw Error("float out of 64-bit integer range");
    }
    return static_cast<long long>(truncated);
}

long long as_int(const Value& value) {
    switch (value.tag) {
        case Tag::Int: return value.i;
        case Tag::Bool: return value.b ? 1 : 0;
        case Tag::Float: return double_to_int_checked(value.f);
        default: throw Error("expected an integer");
    }
}

// --------------------------------------------------------------- UTF-8 helpers
// Byte length is `text.size()`; Python string lengths, indices, slices, and
// str.find() offsets all operate in Unicode code points.
std::size_t utf8_char_width(const std::string& text, std::size_t byte_index) {
    const unsigned char lead = static_cast<unsigned char>(text[byte_index]);
    std::size_t width = 1;
    if (lead < 0x80) {
        width = 1;
    } else if ((lead & 0xE0) == 0xC0) {
        width = 2;
    } else if ((lead & 0xF0) == 0xE0) {
        width = 3;
    } else if ((lead & 0xF8) == 0xF0) {
        width = 4;
    }
    if (byte_index + width > text.size()) {
        return 1;
    }
    for (std::size_t offset = 1; offset < width; ++offset) {
        if ((static_cast<unsigned char>(text[byte_index + offset]) & 0xC0) != 0x80) {
            return 1;
        }
    }
    return width;
}

std::size_t utf8_codepoint_len(const std::string& text) {
    std::size_t count = 0;
    for (std::size_t index = 0; index < text.size();) {
        index += utf8_char_width(text, index);
        ++count;
    }
    return count;
}

std::string utf8_codepoint_at(const std::string& text, std::size_t cp_index) {
    std::size_t current = 0;
    for (std::size_t index = 0; index < text.size();) {
        const std::size_t width = utf8_char_width(text, index);
        if (current == cp_index) {
            return text.substr(index, width);
        }
        index += width;
        ++current;
    }
    throw Error("index out of range");
}

std::size_t utf8_codepoint_to_byte_offset(const std::string& text, std::size_t cp_index) {
    std::size_t current = 0;
    std::size_t index = 0;
    while (index < text.size() && current < cp_index) {
        index += utf8_char_width(text, index);
        ++current;
    }
    return index;
}

std::size_t utf8_byte_to_codepoint_index(const std::string& text, std::size_t byte_offset) {
    const std::size_t limit = std::min(byte_offset, text.size());
    std::size_t count = 0;
    for (std::size_t index = 0; index < limit;) {
        const std::size_t width = utf8_char_width(text, index);
        if (index + width > limit) {
            break;
        }
        index += width;
        ++count;
    }
    return count;
}

unsigned long long range_length_u64(const RangeObj& range) {
    if (range.step > 0) {
        if (range.stop <= range.start) {
            return 0;
        }
        const unsigned long long span =
            static_cast<unsigned long long>(range.stop)
            - static_cast<unsigned long long>(range.start);
        const unsigned long long step = static_cast<unsigned long long>(range.step);
        return (span - 1ULL) / step + 1ULL;
    }
    if (range.stop >= range.start) {
        return 0;
    }
    const unsigned long long span =
        static_cast<unsigned long long>(range.start)
        - static_cast<unsigned long long>(range.stop);
    const unsigned long long step = 0ULL - static_cast<unsigned long long>(range.step);
    return (span - 1ULL) / step + 1ULL;
}

// ------------------------------------------------------------------ comparison
enum class PartialOrder { Less, Equal, Greater, Unordered };

PartialOrder compare_int_double(long long integer, double floating) {
    if (std::isnan(floating)) {
        return PartialOrder::Unordered;
    }
    constexpr double kMinDouble = -9223372036854775808.0;
    constexpr double kMaxExclusive = 9223372036854775808.0;
    if (floating <= kMinDouble) {
        if (floating == kMinDouble && integer == std::numeric_limits<long long>::min()) {
            return PartialOrder::Equal;
        }
        return PartialOrder::Greater;
    }
    if (floating >= kMaxExclusive) {
        return PartialOrder::Less;
    }
    const double truncated = std::trunc(floating);
    const auto trunc_int = static_cast<long long>(truncated);
    if (integer < trunc_int) {
        return PartialOrder::Less;
    }
    if (integer > trunc_int) {
        return PartialOrder::Greater;
    }
    if (floating > truncated) {
        return PartialOrder::Less;
    }
    if (floating < truncated) {
        return PartialOrder::Greater;
    }
    return PartialOrder::Equal;
}

bool values_equal(const Value& left, const Value& right, int depth = 0) {
    if (depth > 64) {
        throw Error("maximum comparison recursion depth exceeded");
    }
    if (is_number(left) && is_number(right)) {
        if (left.tag == Tag::Float && right.tag == Tag::Float) {
            return left.f == right.f;
        }
        if (left.tag == Tag::Float) {
            return compare_int_double(as_int(right), left.f) == PartialOrder::Equal;
        }
        if (right.tag == Tag::Float) {
            return compare_int_double(as_int(left), right.f) == PartialOrder::Equal;
        }
        return as_int(left) == as_int(right);
    }
    if (left.tag != right.tag) {
        return false;
    }
    switch (left.tag) {
        case Tag::Nil: return true;
        case Tag::Bool: return left.b == right.b;
        case Tag::Int: return left.i == right.i;
        case Tag::Float: return left.f == right.f;
        case Tag::Str: return as_str(left).text == as_str(right).text;
        case Tag::List:
        case Tag::Tuple: {
            const std::vector<Value>& first = left.tag == Tag::List
                ? as_list(left).items : as_tuple(left).items;
            const std::vector<Value>& second = right.tag == Tag::List
                ? as_list(right).items : as_tuple(right).items;
            if (first.size() != second.size()) {
                return false;
            }
            for (std::size_t index = 0; index < first.size(); ++index) {
                if (!values_equal(first[index], second[index], depth + 1)) {
                    return false;
                }
            }
            return true;
        }
        case Tag::Set: {
            const std::vector<Value>& first = as_set(left).items;
            const std::vector<Value>& second = as_set(right).items;
            if (first.size() != second.size()) {
                return false;
            }
            for (const Value& item : first) {
                bool found = false;
                for (const Value& candidate : second) {
                    if (values_equal(item, candidate, depth + 1)) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    return false;
                }
            }
            return true;
        }
        case Tag::Dict: {
            const DictObj& first = as_dict(left);
            const DictObj& second = as_dict(right);
            if (first.items.size() != second.items.size()) {
                return false;
            }
            for (const auto& item : first.items) {
                bool found = false;
                for (const auto& candidate : second.items) {
                    if (values_equal(item.first, candidate.first, depth + 1)
                        && values_equal(item.second, candidate.second, depth + 1)) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    return false;
                }
            }
            return true;
        }
        default:
            return left.obj == right.obj;
    }
}

PartialOrder compare_values(const Value& left, const Value& right) {
    if (is_number(left) && is_number(right)) {
        if (left.tag == Tag::Float && right.tag == Tag::Float) {
            if (std::isnan(left.f) || std::isnan(right.f)) {
                return PartialOrder::Unordered;
            }
            return left.f < right.f ? PartialOrder::Less
                : (left.f > right.f ? PartialOrder::Greater : PartialOrder::Equal);
        }
        if (left.tag == Tag::Float) {
            const PartialOrder rev = compare_int_double(as_int(right), left.f);
            if (rev == PartialOrder::Less) return PartialOrder::Greater;
            if (rev == PartialOrder::Greater) return PartialOrder::Less;
            return rev;
        }
        if (right.tag == Tag::Float) {
            return compare_int_double(as_int(left), right.f);
        }
        const long long first = as_int(left);
        const long long second = as_int(right);
        return first < second ? PartialOrder::Less
            : (first > second ? PartialOrder::Greater : PartialOrder::Equal);
    }
    if (left.tag == Tag::Str && right.tag == Tag::Str) {
        const int result = as_str(left).text.compare(as_str(right).text);
        return result < 0 ? PartialOrder::Less
            : (result > 0 ? PartialOrder::Greater : PartialOrder::Equal);
    }
    throw Error("values are not orderable");
}

bool truthy(const Value& value) {
    switch (value.tag) {
        case Tag::Nil: return false;
        case Tag::Bool: return value.b;
        case Tag::Int: return value.i != 0;
        case Tag::Float: return value.f != 0.0;
        case Tag::Str: return !as_str(value).text.empty();
        case Tag::List: return !as_list(value).items.empty();
        case Tag::Tuple: return !as_tuple(value).items.empty();
        case Tag::Dict: return !as_dict(value).items.empty();
        case Tag::Set: return !as_set(value).items.empty();
        default: return true;
    }
}

std::size_t length_of(const Value& value) {
    switch (value.tag) {
        case Tag::Str: return utf8_codepoint_len(as_str(value).text);
        case Tag::List: return as_list(value).items.size();
        case Tag::Tuple: return as_tuple(value).items.size();
        case Tag::Dict: return as_dict(value).items.size();
        case Tag::Set: return as_set(value).items.size();
        case Tag::Range: {
            const unsigned long long count = range_length_u64(as_range(value));
            if (count > static_cast<unsigned long long>(std::numeric_limits<long long>::max())) {
                throw Error("range length overflows 64-bit integer");
            }
            return static_cast<std::size_t>(count);
        }
        default: throw Error("object has no length");
    }
}

// Python slice semantics over a materialized sequence (overflow-safe for extreme steps).
std::vector<Value> slice_vector(const std::vector<Value>& source, const SliceObj& slice) {
    const long long size = static_cast<long long>(source.size());
    const long long step = slice.step.tag == Tag::Nil ? 1 : as_int(slice.step);
    if (step == 0) {
        throw Error("slice step cannot be zero");
    }
    const auto clamp_index = [size](long long raw, long long lo, long long hi) -> long long {
        if (raw < 0) {
            if (raw < -size) {
                return lo;
            }
            raw += size;
        }
        if (raw < lo) return lo;
        if (raw > hi) return hi;
        return raw;
    };
    long long start = 0;
    long long stop = 0;
    if (step > 0) {
        start = slice.lower.tag == Tag::Nil ? 0 : clamp_index(as_int(slice.lower), 0LL, size);
        stop = slice.upper.tag == Tag::Nil ? size : clamp_index(as_int(slice.upper), 0LL, size);
    } else {
        start = slice.lower.tag == Tag::Nil ? size - 1 : clamp_index(as_int(slice.lower), -1LL, size - 1);
        stop = slice.upper.tag == Tag::Nil ? -1 : clamp_index(as_int(slice.upper), -1LL, size - 1);
    }
    std::vector<Value> picked;
    unsigned long long count = 0;
    if (step > 0) {
        if (start < stop) {
            const unsigned long long span =
                static_cast<unsigned long long>(stop) - static_cast<unsigned long long>(start);
            count = (span - 1ULL) / static_cast<unsigned long long>(step) + 1ULL;
        }
    } else {
        if (start > stop) {
            const unsigned long long span =
                static_cast<unsigned long long>(start) - static_cast<unsigned long long>(stop);
            const unsigned long long ustep = 0ULL - static_cast<unsigned long long>(step);
            count = (span - 1ULL) / ustep + 1ULL;
        }
    }
    picked.reserve(static_cast<std::size_t>(count));
    for (unsigned long long k = 0; k < count; ++k) {
        const long long index = static_cast<long long>(
            static_cast<unsigned long long>(start) + k * static_cast<unsigned long long>(step));
        picked.push_back(source[static_cast<std::size_t>(index)]);
    }
    return picked;
}

// -------------------------------------------------------------------- printing
void append_utf8(std::string& out, std::uint32_t code);

std::string quote_string(const std::string& text) {
    const bool has_single = text.find('\'') != std::string::npos;
    const bool has_double = text.find('"') != std::string::npos;
    const char quote = (has_single && !has_double) ? '"' : '\'';
    std::string result(1, quote);
    for (const char character : text) {
        switch (character) {
            case '\\': result += "\\\\"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            case '\0': result += "\\x00"; break;
            default:
                if (character == quote) {
                    result += '\\';
                }
                result += character;
        }
    }
    result += quote;
    return result;
}

std::string format_double(double value) {
    if (std::isnan(value)) {
        return "nan";
    }
    if (std::isinf(value)) {
        return value < 0 ? "-inf" : "inf";
    }
    char buffer[64];
    for (int precision = 15; precision <= 17; ++precision) {
        std::snprintf(buffer, sizeof(buffer), "%.*g", precision, value);
        if (std::strtod(buffer, nullptr) == value) {
            break;
        }
    }
    std::string text(buffer);
    if (text.find('.') == std::string::npos && text.find('e') == std::string::npos
        && text.find("inf") == std::string::npos && text.find("nan") == std::string::npos) {
        text += ".0";
    }
    return text;
}

std::string repr(const Value& value, int depth = 0);

std::string repr_items(const std::vector<Value>& items, const char* open, const char* close, int depth) {
    std::string out(open);
    for (std::size_t index = 0; index < items.size(); ++index) {
        if (index != 0) {
            out += ", ";
        }
        out += repr(items[index], depth + 1);
    }
    out += close;
    return out;
}

std::string repr(const Value& value, int depth) {
    if (depth > 64) {
        return "...";
    }
    switch (value.tag) {
        case Tag::Nil: return "None";
        case Tag::Bool: return value.b ? "True" : "False";
        case Tag::Int: return std::to_string(value.i);
        case Tag::Float: return format_double(value.f);
        case Tag::Str: return quote_string(as_str(value).text);
        case Tag::List: return repr_items(as_list(value).items, "[", "]", depth);
        case Tag::Tuple: {
            const std::string inner = repr_items(as_tuple(value).items, "(", ")", depth);
            return as_tuple(value).items.size() == 1 ? inner.substr(0, inner.size() - 1) + ",)" : inner;
        }
        case Tag::Dict: {
            std::string out = "{";
            const auto& items = as_dict(value).items;
            for (std::size_t index = 0; index < items.size(); ++index) {
                if (index != 0) {
                    out += ", ";
                }
                out += repr(items[index].first, depth + 1) + ": " + repr(items[index].second, depth + 1);
            }
            out += "}";
            return out;
        }
        case Tag::Set: {
            if (as_set(value).items.empty()) {
                return "set()";
            }
            return repr_items(as_set(value).items, "{", "}", depth);
        }
        case Tag::Range: {
            const RangeObj& range = as_range(value);
            if (range.step == 1) {
                return "range(" + std::to_string(range.start) + ", " + std::to_string(range.stop) + ")";
            }
            return "range(" + std::to_string(range.start) + ", " + std::to_string(range.stop) + ", "
                + std::to_string(range.step) + ")";
        }
        case Tag::Func: return "<function>";
        case Tag::Cell: return "<cell>";
        case Tag::Iter: return "<iterator>";
        case Tag::Slice: return "<slice>";
        case Tag::File: return "<file>";
    }
    return "<?>";
}

std::string to_text(const Value& value) {
    return value.tag == Tag::Str ? as_str(value).text : repr(value);
}

void append_utf8(std::string& out, std::uint32_t code) {
    if (code > 0x10FFFFU || (code >= 0xD800U && code <= 0xDFFFU)) {
        throw Error("invalid Unicode code point");
    }
    if (code < 0x80) {
        out += static_cast<char>(code);
    } else if (code < 0x800) {
        out += static_cast<char>(0xC0 | (code >> 6));
        out += static_cast<char>(0x80 | (code & 0x3F));
    } else if (code < 0x10000) {
        out += static_cast<char>(0xE0 | (code >> 12));
        out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (code & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (code >> 18));
        out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (code & 0x3F));
    }
}

// ----------------------------------------------------------------------- dicts
Value* dict_find(DictObj& dict, const Value& key) {
    for (auto& item : dict.items) {
        if (values_equal(item.first, key)) {
            return &item.second;
        }
    }
    return nullptr;
}

void dict_set(DictObj& dict, const Value& key, const Value& value) {
    if (Value* existing = dict_find(dict, key)) {
        *existing = value;
        return;
    }
    dict.items.emplace_back(key, value);
}

// ------------------------------------------------------------------------ code
struct Instr {
    int op = 0;
    std::vector<long long> args;
    int line = 0;
};

struct Program {
    std::vector<Instr> instrs;
    std::unordered_map<long long, std::string> names;
    std::unordered_map<long long, std::pair<long long, long long>> funcs;
};

std::string read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw Error("cannot open " + path);
    }
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

// SpaceLang v1 format header and opcode operand counts.
// PUSH_INT (1), PUSH_STR (15), jumps (10, 11, 12, 23), and TRY (45) decode
// signed zigzag/relative values explicitly.
constexpr long long kMagicPrefix = 55;
constexpr long long kMinFormatVersion = 1;
constexpr long long kFormatVersion = 2;
constexpr long long kNameTableMarker = 49;
constexpr long long kClosureFlagVarargs = 1;
constexpr long long kClosureFlagKwargs = 2;
constexpr long long kClosureFlagLegacy = 4;

const int kArity[49] = {
    0, 1, 1, 1, 1, 1, 1, 2, 2, 2,
    1, 1, 1, 1, 0, 0, 0, 2, 0, 1,
    1, 0, 0, 1, 1, 1, 1, 1, 0, 1,
    1, 0, 0, 0, 0, 1, 2, 0, 3, 1,
    8, 1, 1, 1, 1, 2, 0, 0, 0,
};

long long decode_zigzag(long long encoded) {
    return encoded % 2 == 0 ? encoded / 2 : -(encoded + 1) / 2;
}

std::vector<long long> tokenize(const std::string& text) {
    std::vector<long long> tokens;
    long long run = 0;
    for (const char character : text) {
        if (character == ' ') {
            ++run;
        } else if (character == '\n') {
            tokens.push_back(run);
            run = 0;
        } else if (character == '\r') {
            continue;
        } else {
            throw Error("invalid character in .sp file");
        }
    }
    if (run != 0) {
        tokens.push_back(run);
    }
    return tokens;
}

int hex_digit(char character) {
    if (character >= '0' && character <= '9') {
        return character - '0';
    }
    if (character >= 'a' && character <= 'f') {
        return character - 'a' + 10;
    }
    if (character >= 'A' && character <= 'F') {
        return character - 'A' + 10;
    }
    throw Error("bad hex digit in name table");
}

// The name table is a JSON object of "name": id pairs with ASCII escapes.
std::unordered_map<long long, std::string> parse_name_json(const std::string& text) {
    std::unordered_map<long long, std::string> by_id;
    std::size_t index = text.find('{');
    if (index == std::string::npos) {
        return by_id;
    }
    ++index;
    while (index < text.size()) {
        std::size_t quote = text.find('"', index);
        if (quote == std::string::npos) {
            break;
        }
        index = quote + 1;
        std::string key;
        bool closed = false;
        while (index < text.size()) {
            const char character = text[index];
            if (character == '\\' && index + 1 < text.size()) {
                const char escape = text[index + 1];
                if (escape == 'u') {
                    if (index + 5 >= text.size()) {
                        break;
                    }
                    std::uint32_t code = 0;
                    for (int offset = 0; offset < 4; ++offset) {
                        code = code * 16 + static_cast<std::uint32_t>(hex_digit(text[index + 2 + offset]));
                    }
                    append_utf8(key, code);
                    index += 6;
                } else {
                    key += (escape == 'n') ? '\n' : (escape == 't') ? '\t' : (escape == 'r') ? '\r' : escape;
                    index += 2;
                }
            } else if (character == '"') {
                ++index;
                closed = true;
                break;
            } else {
                key += character;
                ++index;
            }
        }
        if (!closed) {
            break;
        }
        const std::size_t colon = text.find(':', index);
        if (colon == std::string::npos) {
            break;
        }
        index = colon + 1;
        long long id = 0;
        while (index < text.size() && text[index] != ',' && text[index] != '}') {
            if (text[index] >= '0' && text[index] <= '9') {
                id = id * 10 + (text[index] - '0');
            }
            ++index;
        }
        by_id[id] = key;
        if (index < text.size() && text[index] == ',') {
            ++index;
            continue;
        }
        break;
    }
    return by_id;
}

std::unordered_map<long long, std::string> parse_names(const std::vector<long long>& codes) {
    std::string text;
    for (const long long code : codes) {
        append_utf8(text, static_cast<std::uint32_t>(code));
    }
    return parse_name_json(text);
}

// Programs produced by some quine workflows keep names in a sidecar file.
std::string sidecar_path(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    const std::size_t dot = path.find_last_of('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        return path.substr(0, dot) + ".names.json";
    }
    return path + ".names.json";
}

std::vector<long long> decode_utf8_tokens(
    const std::vector<long long>& tokens,
    std::size_t start,
    std::size_t byte_len
) {
    std::vector<long long> codepoints;
    codepoints.reserve(byte_len);
    std::size_t offset = 0;
    const auto read_byte = [&](std::size_t pos) -> unsigned int {
        const long long raw = tokens[start + pos];
        if (raw < 0 || raw > 255) {
            throw Error("PUSH_STR UTF-8 byte out of range");
        }
        return static_cast<unsigned int>(raw);
    };
    while (offset < byte_len) {
        const unsigned int b0 = read_byte(offset);
        if (b0 < 0x80U) {
            codepoints.push_back(static_cast<long long>(b0));
            offset += 1;
        } else if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (offset + 1 >= byte_len) {
                throw Error("truncated UTF-8 sequence in PUSH_STR");
            }
            const unsigned int b1 = read_byte(offset + 1);
            if ((b1 & 0xC0U) != 0x80U) {
                throw Error("invalid UTF-8 continuation byte in PUSH_STR");
            }
            const unsigned int cp = ((b0 & 0x1FU) << 6) | (b1 & 0x3FU);
            codepoints.push_back(static_cast<long long>(cp));
            offset += 2;
        } else if (b0 >= 0xE0U && b0 <= 0xEFU) {
            if (offset + 2 >= byte_len) {
                throw Error("truncated UTF-8 sequence in PUSH_STR");
            }
            const unsigned int b1 = read_byte(offset + 1);
            const unsigned int b2 = read_byte(offset + 2);
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) {
                throw Error("invalid UTF-8 continuation byte in PUSH_STR");
            }
            if ((b0 == 0xE0U && b1 < 0xA0U) || (b0 == 0xEDU && b1 >= 0xA0U)) {
                throw Error("overlong or surrogate UTF-8 sequence in PUSH_STR");
            }
            const unsigned int cp = ((b0 & 0x0FU) << 12) | ((b1 & 0x3FU) << 6) | (b2 & 0x3FU);
            codepoints.push_back(static_cast<long long>(cp));
            offset += 3;
        } else if (b0 >= 0xF0U && b0 <= 0xF4U) {
            if (offset + 3 >= byte_len) {
                throw Error("truncated UTF-8 sequence in PUSH_STR");
            }
            const unsigned int b1 = read_byte(offset + 1);
            const unsigned int b2 = read_byte(offset + 2);
            const unsigned int b3 = read_byte(offset + 3);
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) {
                throw Error("invalid UTF-8 continuation byte in PUSH_STR");
            }
            if ((b0 == 0xF0U && b1 < 0x90U) || (b0 == 0xF4U && b1 >= 0x90U)) {
                throw Error("overlong or out-of-range UTF-8 sequence in PUSH_STR");
            }
            const unsigned int cp =
                ((b0 & 0x07U) << 18) | ((b1 & 0x3FU) << 12) | ((b2 & 0x3FU) << 6) | (b3 & 0x3FU);
            codepoints.push_back(static_cast<long long>(cp));
            offset += 4;
        } else {
            throw Error("invalid UTF-8 leading byte in PUSH_STR");
        }
    }
    return codepoints;
}

Program decode(const std::vector<long long>& tokens) {
    Program program;
    if (tokens.empty()) {
        return program;
    }
    if (tokens.size() < 2
        || tokens[0] != kMagicPrefix
        || tokens[1] < kMinFormatVersion
        || tokens[1] > kFormatVersion) {
        throw Error("expected SpaceLang v1/v2 header (55, 1|2)");
    }
    const long long version = tokens[1];
    std::size_t index = 2;
    while (index < tokens.size()) {
        const long long op = tokens[index++];
        if (op == kNameTableMarker) {
            if (index >= tokens.size()) {
                throw Error("truncated name table");
            }
            const long long length = tokens[index++];
            if (length < 0 || static_cast<std::size_t>(length) > tokens.size() - index) {
                throw Error("truncated name table");
            }
            std::vector<long long> codes;
            codes.reserve(static_cast<std::size_t>(length));
            for (long long offset = 0; offset < length; ++offset) {
                codes.push_back(tokens[index++]);
            }
            program.names = parse_names(codes);
            break;
        }
        if (op < 0 || op > 48) {
            throw Error("unknown opcode " + std::to_string(op));
        }
        const long long ip = static_cast<long long>(program.instrs.size());
        Instr instr;
        instr.op = static_cast<int>(op);
        if (op == 1) {  // PUSH_INT
            if (index >= tokens.size()) {
                throw Error("truncated PUSH_INT instruction");
            }
            instr.args.push_back(decode_zigzag(tokens[index++]));
        } else if (op == 15) {  // PUSH_STR
            if (index >= tokens.size()) {
                throw Error("truncated PUSH_STR instruction");
            }
            const long long length = tokens[index++];
            if (length < 0 || static_cast<std::size_t>(length) > tokens.size() - index) {
                throw Error("truncated PUSH_STR instruction");
            }
            if (version == 2) {
                const auto cps = decode_utf8_tokens(tokens, index, static_cast<std::size_t>(length));
                index += static_cast<std::size_t>(length);
                instr.args.push_back(static_cast<long long>(cps.size()));
                for (const long long cp : cps) {
                    instr.args.push_back(cp);
                }
            } else {
                instr.args.push_back(length);
                for (long long offset = 0; offset < length; ++offset) {
                    instr.args.push_back(tokens[index++]);
                }
            }
        } else if (op == 10 || op == 11 || op == 12 || op == 23) {  // JMP/JZ/JNZ/FOR_ITER
            if (index >= tokens.size()) {
                throw Error("truncated jump instruction");
            }
            const long long target = ip + decode_zigzag(tokens[index++]);
            if (target < 0) {
                throw Error("negative relative jump target");
            }
            instr.args.push_back(target);
        } else if (op == 45) {  // TRY
            for (int offset = 0; offset < 2; ++offset) {
                if (index >= tokens.size()) {
                    throw Error("truncated TRY instruction");
                }
                const long long raw = tokens[index++];
                if (raw == 0) {
                    instr.args.push_back(0);
                } else {
                    const long long target = ip + decode_zigzag(raw);
                    if (target <= 0) {
                        throw Error("invalid relative TRY target");
                    }
                    instr.args.push_back(target);
                }
            }
        } else {
            const int arity = kArity[op];
            if (static_cast<std::size_t>(arity) > tokens.size() - index) {
                throw Error("truncated instruction");
            }
            for (int offset = 0; offset < arity; ++offset) {
                instr.args.push_back(tokens[index++]);
            }
        }
        program.instrs.push_back(std::move(instr));
    }

    // Function ranges: same rule as spacelang/ir.py (next DEF bounds a body).
    std::vector<std::size_t> definitions;
    for (std::size_t ip = 0; ip < program.instrs.size(); ++ip) {
        if (program.instrs[ip].op == 17) {
            definitions.push_back(ip);
        }
    }
    for (std::size_t position = 0; position < definitions.size(); ++position) {
        const std::size_t start = definitions[position];
        const std::size_t limit = position + 1 < definitions.size()
            ? definitions[position + 1]
            : program.instrs.size();
        std::size_t end = limit;
        bool found_ret = false;
        for (std::size_t cursor = limit; cursor > start + 1; --cursor) {
            if (program.instrs[cursor - 1].op == 16) {  // RET
                end = cursor;
                found_ret = true;
                break;
            }
        }
        if (!found_ret) {
            for (std::size_t cursor = start + 1; cursor < limit; ++cursor) {
                if (program.instrs[cursor].op == 48) {  // HALT
                    end = cursor;
                    break;
                }
            }
        }
        program.funcs[program.instrs[start].args.at(0)] = {
            static_cast<long long>(start + 1), static_cast<long long>(end)};
    }
    return program;
}

// ---------------------------------------------------------------------- runtime
struct Frame {
    long long func_id = 0;
    long long return_ip = 0;
    std::size_t stack_depth = 0;
    std::vector<Value> locals;
    std::vector<char> initialized;
    std::vector<Value> cells;
};

class VM {
public:
    explicit VM(Program program) : program_(std::move(program)) {}

    void set_program_arguments(const std::string& path, const std::vector<std::string>& arguments);
    Value run();
    bool global_is_nonzero(const std::string& key) const {
        const auto found = globals_.find(key);
        return found != globals_.end() && truthy(found->second);
    }

private:
    Program program_;
    std::vector<Value> stack_;
    std::vector<Frame> frames_;
    std::map<std::string, Value> globals_;
    long long ip_ = 0;

    const std::string& name(long long id) const {
        const auto found = program_.names.find(id);
        if (found == program_.names.end()) {
            throw Error("unknown name id " + std::to_string(id));
        }
        return found->second;
    }

    Value pop() {
        if (stack_.empty()) {
            throw Error("stack underflow");
        }
        Value value = std::move(stack_.back());
        stack_.pop_back();
        return value;
    }

    void push(Value value) { stack_.push_back(std::move(value)); }

    std::vector<Value> pop_values(long long count) {
        if (count < 0 || static_cast<std::size_t>(count) > stack_.size()) {
            throw Error("stack underflow");
        }
        std::vector<Value> values(static_cast<std::size_t>(count));
        for (long long index = count - 1; index >= 0; --index) {
            values[static_cast<std::size_t>(index)] = pop();
        }
        return values;
    }

    std::map<std::string, Value> pop_keywords(long long count) {
        if (count < 0) {
            throw Error("negative keyword count");
        }
        std::vector<std::pair<std::string, Value>> items;
        items.reserve(static_cast<std::size_t>(count));
        for (long long index = 0; index < count; ++index) {
            Value value = pop();
            const long long key_id = require_int_id(pop(), "keyword arguments");
            items.emplace_back(name(key_id), std::move(value));
        }
        std::map<std::string, Value> keywords;
        for (auto it = items.rbegin(); it != items.rend(); ++it) {
            if (keywords.count(it->first)) {
                throw Error("multiple values for keyword '" + it->first + "'");
            }
            keywords[it->first] = std::move(it->second);
        }
        return keywords;
    }

    void push_frame(long long func_id, std::vector<Value> locals, long long return_ip,
                    std::vector<Value> cells);

    Value call_builtin(long long func_id, std::vector<Value> args, std::map<std::string, Value> keywords);
    Value call_method(const std::string& method, Value receiver, std::vector<Value> args);
    Value binary(int op, const Value& left, const Value& right);
    Value call_value(const Value& callable, std::vector<Value> args, std::map<std::string, Value> keywords);
    std::vector<Value> bind(const FuncObj& closure, const std::vector<Value>& positional,
                            const std::map<std::string, Value>& keywords);
    Value make_iter(const Value& value);
    Value make_closure(const Instr& instr);
    Value index_value(const Value& container, const Value& key);
    void store_index(const Value& container, const Value& key, const Value& value);
};

void VM::push_frame(long long func_id, std::vector<Value> locals, long long return_ip,
                    std::vector<Value> cells) {
    if (frames_.size() >= 10000) {
        throw Error("maximum recursion depth exceeded");
    }
    Frame frame;
    frame.func_id = func_id;
    frame.return_ip = return_ip;
    frame.stack_depth = stack_.size();
    frame.locals = std::move(locals);
    frame.initialized.assign(frame.locals.size(), 1);
    frame.cells = std::move(cells);
    frames_.push_back(std::move(frame));
}

Value VM::call_builtin(long long func_id, std::vector<Value> args, std::map<std::string, Value> keywords) {
    switch (func_id) {
        case 0: {  // print
            std::string separator = " ";
            std::string ending = "\n";
            if (keywords.count("sep")) {
                separator = to_text(keywords["sep"]);
            }
            if (keywords.count("end")) {
                ending = to_text(keywords["end"]);
            }
            std::string out;
            for (std::size_t index = 0; index < args.size(); ++index) {
                if (index != 0) {
                    out += separator;
                }
                out += to_text(args[index]);
            }
            out += ending;
            std::fwrite(out.data(), 1, out.size(), stdout);
            std::fflush(stdout);
            return make_nil();
        }
        case 1: {  // input
            if (!args.empty()) {
                const std::string prompt = to_text(args[0]);
                std::fwrite(prompt.data(), 1, prompt.size(), stdout);
                std::fflush(stdout);
            }
            std::string line;
            if (!std::getline(std::cin, line)) {
                throw Error("EOF while reading input");
            }
            return make_str(line);
        }
        case 2:
            return make_int(static_cast<long long>(length_of(args.at(0))));
        case 3: {
            const Value& source = args.at(0);
            if (source.tag == Tag::Int) {
                return source;
            }
            if (source.tag == Tag::Float) {
                return make_int(double_to_int_checked(source.f));
            }
            if (source.tag == Tag::Bool) {
                return make_int(source.b ? 1 : 0);
            }
            if (source.tag == Tag::Str) {
                const std::string& raw = as_str(source).text;
                std::size_t start = 0;
                std::size_t end = raw.size();
                while (start < end && std::isspace(static_cast<unsigned char>(raw[start]))) {
                    ++start;
                }
                while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) {
                    --end;
                }
                const std::string text = raw.substr(start, end - start);
                int base = 10;
                if (args.size() >= 2) {
                    const long long parsed_base = as_int(args[1]);
                    if (parsed_base != 0 && (parsed_base < 2 || parsed_base > 36)) {
                        throw Error("int() base must be >= 2 and <= 36, or 0");
                    }
                    base = static_cast<int>(parsed_base);
                }
                std::size_t used = 0;
                const long long value = std::stoll(text, &used, base);
                if (used != text.size()) {
                    throw Error("invalid literal for int(): " + quote_string(raw));
                }
                return make_int(value);
            }
            throw Error("int() cannot convert this value");
        }
        case 4:
            if (args.at(0).tag == Tag::Str) {
                return make_float(std::stod(as_str(args.at(0)).text));
            }
            return make_float(as_double(args.at(0)));
        case 5:
            return make_str(to_text(args.at(0)));
        case 6:
            return make_bool(truthy(args.at(0)));
        case 7:
            if (args.at(0).tag == Tag::Int || args.at(0).tag == Tag::Bool) {
                const long long value = as_int(args.at(0));
                if (value == std::numeric_limits<long long>::min()) {
                    throw Error("integer overflow in abs()");
                }
                return make_int(std::llabs(value));
            }
            return make_float(std::fabs(as_double(args.at(0))));
        case 8: {  // range
            if (args.empty() || args.size() > 3) {
                throw Error("range() takes 1 to 3 arguments");
            }
            long long start = 0;
            long long stop = 0;
            long long step = 1;
            if (args.size() == 1) {
                stop = as_int(args[0]);
            } else {
                start = as_int(args[0]);
                stop = as_int(args[1]);
                if (args.size() == 3) {
                    step = as_int(args[2]);
                }
            }
            if (step == 0) {
                throw Error("range() step must not be zero");
            }
            return make_range(start, stop, step);
        }
        case 9: {  // type: the subset has no type objects, so report a name
            switch (args.at(0).tag) {
                case Tag::Nil: return make_str("NoneType");
                case Tag::Bool: return make_str("bool");
                case Tag::Int: return make_str("int");
                case Tag::Float: return make_str("float");
                case Tag::Str: return make_str("str");
                case Tag::List: return make_str("list");
                case Tag::Tuple: return make_str("tuple");
                case Tag::Dict: return make_str("dict");
                case Tag::Set: return make_str("set");
                case Tag::Range: return make_str("range");
                case Tag::File: return make_str("TextIOWrapper");
                default: return make_str("object");
            }
        }
        case 10: {  // open(path, mode="r")
            if (args.empty()) {
                throw Error("open() requires a path");
            }
            const std::string path = as_str(args.at(0)).text;
            std::string mode = "r";
            if (args.size() > 1) {
                mode = as_str(args.at(1)).text;
            }
            std::string c_mode = "rb";
            if (mode.find('a') != std::string::npos) {
                c_mode = "ab";
            } else if (mode.find('w') != std::string::npos) {
                c_mode = "wb";
            }
            std::FILE* handle = std::fopen(path.c_str(), c_mode.c_str());
            if (handle == nullptr) {
                throw Error("cannot open " + path);
            }
            auto file = std::make_shared<FileObj>();
            file->handle = handle;
            Value result;
            result.tag = Tag::File;
            result.obj = file;
            return result;
        }
        case 13:
            return make_bool(args.at(0).tag == Tag::Func);
        case 14:
            return make_str(repr(args.at(0)));
        case 16: {  // set
            std::vector<Value> items;
            if (!args.empty()) {
                const std::vector<Value> source = args[0].tag == Tag::Set
                    ? as_set(args[0]).items
                    : as_iter(make_iter(args[0])).items;
                for (const Value& item : source) {
                    bool seen = false;
                    for (const Value& existing : items) {
                        if (values_equal(existing, item)) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        items.push_back(item);
                    }
                }
            }
            Value result = make_set();
            as_set(result).items = std::move(items);
            return result;
        }
        default:
            throw Error("unsupported builtin " + std::to_string(func_id));
    }
}

Value VM::call_method(const std::string& method, Value receiver, std::vector<Value> args) {
    if (receiver.tag == Tag::Str) {
        const std::string& text = as_str(receiver).text;
        if (method == "upper" || method == "lower") {
            std::string out = text;
            for (char& character : out) {
                character = method == "upper"
                    ? static_cast<char>(std::toupper(static_cast<unsigned char>(character)))
                    : static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
            }
            return make_str(out);
        }
        if (method == "strip") {
            std::size_t begin = 0;
            std::size_t end = text.size();
            while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) {
                ++begin;
            }
            while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
                --end;
            }
            return make_str(text.substr(begin, end - begin));
        }
        if (method == "join") {
            const Value& parts = args.at(0);
            std::vector<Value> items = as_iter(make_iter(parts)).items;
            std::string out;
            for (std::size_t index = 0; index < items.size(); ++index) {
                if (index != 0) {
                    out += text;
                }
                if (items[index].tag != Tag::Str) {
                    throw Error("join() requires strings");
                }
                out += as_str(items[index]).text;
            }
            return make_str(out);
        }
        if (method == "split") {
            std::string separator = " ";
            if (!args.empty()) {
                separator = as_str(args.at(0)).text;
            }
            if (separator.empty()) {
                throw Error("empty separator");
            }
            std::vector<Value> parts;
            std::size_t start = 0;
            while (true) {
                const std::size_t found = text.find(separator, start);
                if (found == std::string::npos) {
                    parts.push_back(make_str(text.substr(start)));
                    break;
                }
                parts.push_back(make_str(text.substr(start, found - start)));
                start = found + separator.size();
            }
            return make_list(parts);
        }
        if (method == "find") {
            const std::string& needle = as_str(args.at(0)).text;
            const std::size_t total_cp = utf8_codepoint_len(text);
            auto clamp_cp = [total_cp](long long raw) -> std::size_t {
                const long long len = static_cast<long long>(total_cp);
                if (raw < 0) {
                    if (raw < -len) {
                        return 0;
                    }
                    raw += len;
                }
                if (raw < 0) return 0;
                if (raw > len) return total_cp;
                return static_cast<std::size_t>(raw);
            };
            const std::size_t start_cp = args.size() >= 2 ? clamp_cp(as_int(args[1])) : 0;
            const std::size_t end_cp = args.size() >= 3 ? clamp_cp(as_int(args[2])) : total_cp;
            if (start_cp > end_cp) {
                return make_int(-1);
            }
            const std::size_t start_byte = utf8_codepoint_to_byte_offset(text, start_cp);
            const std::size_t end_byte = utf8_codepoint_to_byte_offset(text, end_cp);
            const std::size_t found = text.find(needle, start_byte);
            if (found == std::string::npos || found + needle.size() > end_byte) {
                return make_int(-1);
            }
            return make_int(static_cast<long long>(utf8_byte_to_codepoint_index(text, found)));
        }
        if (method == "startswith") {
            const std::string& prefix = as_str(args.at(0)).text;
            return make_bool(text.compare(0, prefix.size(), prefix) == 0);
        }
        if (method == "endswith") {
            const std::string& suffix = as_str(args.at(0)).text;
            return make_bool(text.size() >= suffix.size()
                && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0);
        }
        if (method == "replace") {
            const std::string& from = as_str(args.at(0)).text;
            const std::string& to = as_str(args.at(1)).text;
            if (from.empty()) {
                return make_str(text);
            }
            std::string out;
            std::size_t start = 0;
            while (true) {
                const std::size_t found = text.find(from, start);
                if (found == std::string::npos) {
                    out += text.substr(start);
                    break;
                }
                out += text.substr(start, found - start) + to;
                start = found + from.size();
            }
            return make_str(out);
        }
        if (method == "format") {
            std::string out;
            std::size_t auto_index = 0;
            for (std::size_t index = 0; index < text.size(); ++index) {
                if (text[index] == '{' && index + 1 < text.size() && text[index + 1] == '}') {
                    if (auto_index >= args.size()) {
                        throw Error("not enough arguments for format()");
                    }
                    out += to_text(args[auto_index++]);
                    ++index;
                } else if (text[index] == '{' && index + 1 < text.size() && text[index + 1] == '!') {
                    const std::size_t close = text.find('}', index);
                    if (close == std::string::npos || index + 2 >= close || auto_index >= args.size()) {
                        throw Error("bad format() replacement field");
                    }
                    const char conversion = text[index + 2];
                    out += conversion == 'r' ? repr(args[auto_index++]) : to_text(args[auto_index++]);
                    index = close;
                } else {
                    out += text[index];
                }
            }
            return make_str(out);
        }
        throw Error("unsupported str method '" + method + "'");
    }
    if (receiver.tag == Tag::List) {
        ListObj& list = as_list(receiver);
        if (method == "append") {
            list.items.push_back(args.at(0));
            return make_nil();
        }
        if (method == "extend") {
            std::vector<Value> items = as_iter(make_iter(args.at(0))).items;
            list.items.insert(list.items.end(), items.begin(), items.end());
            return make_nil();
        }
        if (method == "pop") {
            if (list.items.empty()) {
                throw Error("pop from empty list");
            }
            long long position = static_cast<long long>(list.items.size()) - 1;
            if (!args.empty()) {
                position = as_int(args[0]);
                if (position < 0) {
                    position += static_cast<long long>(list.items.size());
                }
            }
            if (position < 0 || position >= static_cast<long long>(list.items.size())) {
                throw Error("pop index out of range");
            }
            Value value = list.items[static_cast<std::size_t>(position)];
            list.items.erase(list.items.begin() + position);
            return value;
        }
        if (method == "reverse") {
            std::reverse(list.items.begin(), list.items.end());
            return make_nil();
        }
        if (method == "index") {
            for (std::size_t index = 0; index < list.items.size(); ++index) {
                if (values_equal(list.items[index], args.at(0))) {
                    return make_int(static_cast<long long>(index));
                }
            }
            throw Error("value is not in list");
        }
        if (method == "insert") {
            const long long size = static_cast<long long>(list.items.size());
            long long position = as_int(args.at(0));
            if (position < 0) {
                position += size;
            }
            if (position < 0) {
                position = 0;
            } else if (position > size) {
                position = size;
            }
            list.items.insert(list.items.begin() + position, args.at(1));
            return make_nil();
        }
        throw Error("unsupported list method '" + method + "'");
    }
    if (receiver.tag == Tag::Dict) {
        DictObj& dict = as_dict(receiver);
        if (method == "keys" || method == "values" || method == "items") {
            std::vector<Value> out;
            for (const auto& item : dict.items) {
                if (method == "keys") {
                    out.push_back(item.first);
                } else if (method == "values") {
                    out.push_back(item.second);
                } else {
                    out.push_back(make_tuple({item.first, item.second}));
                }
            }
            return make_list(out);
        }
        if (method == "get") {
            if (const Value* found = dict_find(dict, args.at(0))) {
                return *found;
            }
            return args.size() > 1 ? args[1] : make_nil();
        }
        if (method == "update") {
            Value source = args.at(0);
            if (source.tag != Tag::Dict) {
                throw Error("dict.update() requires a dict");
            }
            // Snapshot items to prevent self-aliasing UAF (e.g. NaN keys in d.update(d)).
            const auto snapshot = as_dict(source).items;
            for (const auto& item : snapshot) {
                dict_set(dict, item.first, item.second);
            }
            return make_nil();
        }
        throw Error("unsupported dict method '" + method + "'");
    }
    if (receiver.tag == Tag::Set) {
        SetObj& set = as_set(receiver);
        if (method == "add") {
            for (const Value& existing : set.items) {
                if (values_equal(existing, args.at(0))) {
                    return make_nil();
                }
            }
            set.items.push_back(args.at(0));
            return make_nil();
        }
        throw Error("unsupported set method '" + method + "'");
    }
    if (receiver.tag == Tag::File) {
        FileObj& file = as_file(receiver);
        if (method == "close") {
            if (file.handle != nullptr) {
                std::fclose(file.handle);
                file.handle = nullptr;
            }
            file.closed = true;
            return make_nil();
        }
        if (file.handle == nullptr) {
            throw Error("I/O operation on a closed file");
        }
        if (method == "flush") {
            std::fflush(file.handle);
            return make_nil();
        }
        if (method == "write") {
            const std::string& text = as_str(args.at(0)).text;
            const std::size_t written = std::fwrite(text.data(), 1, text.size(), file.handle);
            std::fflush(file.handle);
            return make_int(static_cast<long long>(written));
        }
        if (method == "read" || method == "readline") {
            std::string text;
            char buffer[4096];
            if (method == "readline") {
                while (true) {
                    const int next = std::fgetc(file.handle);
                    if (next == EOF) {
                        break;
                    }
                    text += static_cast<char>(next);
                    if (next == '\n') {
                        break;
                    }
                }
                return make_str(text);
            }
            long long remaining = -1;
            if (!args.empty()) {
                remaining = as_int(args[0]);
            }
            while (remaining != 0) {
                const std::size_t wanted = remaining < 0
                    ? sizeof(buffer)
                    : static_cast<std::size_t>(std::min<long long>(remaining, static_cast<long long>(sizeof(buffer))));
                const std::size_t got = std::fread(buffer, 1, wanted, file.handle);
                if (got == 0) {
                    break;
                }
                text.append(buffer, got);
                if (remaining > 0) {
                    remaining -= static_cast<long long>(got);
                }
            }
            return make_str(text);
        }
        throw Error("unsupported file method '" + method + "'");
    }
    throw Error("cannot call method '" + method + "' on this value");
}

Value VM::binary(int op, const Value& left, const Value& right) {
    if (op >= 23 && op <= 34) {
        const auto set_has = [](const std::vector<Value>& items, const Value& needle) {
            for (const Value& existing : items) {
                if (values_equal(existing, needle)) {
                    return true;
                }
            }
            return false;
        };
        switch (op) {
            case 23:  // IADD
                if (left.tag == Tag::List) {
                    Value iter = make_iter(right);
                    const auto& items_to_add = as_iter(iter).items;
                    auto& dst = as_list(left).items;
                    dst.insert(dst.end(), items_to_add.begin(), items_to_add.end());
                    return left;
                }
                op = 1;
                break;
            case 24:  // ISUB
                if (left.tag == Tag::Set && right.tag == Tag::Set) {
                    auto& lhs = as_set(left).items;
                    if (left.obj == right.obj) {
                        lhs.clear();
                        return left;
                    }
                    const auto& rhs = as_set(right).items;
                    std::vector<Value> kept;
                    for (const Value& item : lhs) {
                        if (!set_has(rhs, item)) kept.push_back(item);
                    }
                    lhs.swap(kept);
                    return left;
                }
                op = 2;
                break;
            case 25:  // IMUL
                if (left.tag == Tag::List && (right.tag == Tag::Int || right.tag == Tag::Bool)) {
                    const long long count = as_int(right);
                    auto& items = as_list(left).items;
                    if (count <= 0) {
                        items.clear();
                        return left;
                    }
                    if (count == 1 || items.empty()) {
                        return left;
                    }
                    const std::vector<Value> base = items;
                    items.reserve(base.size() * static_cast<std::size_t>(count));
                    for (long long rep = 1; rep < count; ++rep) {
                        items.insert(items.end(), base.begin(), base.end());
                    }
                    return left;
                }
                op = 3;
                break;
            case 26: op = 4; break;
            case 27: op = 16; break;
            case 28: op = 5; break;
            case 29: op = 17; break;
            case 30: op = 18; break;
            case 31: op = 19; break;
            case 32:  // IAND
                if (left.tag == Tag::Set && right.tag == Tag::Set) {
                    if (left.obj == right.obj) return left;
                    auto& lhs = as_set(left).items;
                    const auto& rhs = as_set(right).items;
                    std::vector<Value> kept;
                    for (const Value& item : lhs) {
                        if (set_has(rhs, item)) kept.push_back(item);
                    }
                    lhs.swap(kept);
                    return left;
                }
                op = 20;
                break;
            case 33:  // IOR
                if (left.tag == Tag::Dict && right.tag == Tag::Dict) {
                    if (left.obj == right.obj) return left;
                    auto& dst = as_dict(left);
                    for (const auto& entry : as_dict(right).items) {
                        dict_set(dst, entry.first, entry.second);
                    }
                    return left;
                }
                if (left.tag == Tag::Set && right.tag == Tag::Set) {
                    if (left.obj == right.obj) return left;
                    auto& lhs = as_set(left).items;
                    for (const Value& item : as_set(right).items) {
                        if (!set_has(lhs, item)) lhs.push_back(item);
                    }
                    return left;
                }
                op = 21;
                break;
            case 34:  // IXOR
                if (left.tag == Tag::Set && right.tag == Tag::Set) {
                    auto& lhs = as_set(left).items;
                    if (left.obj == right.obj) {
                        lhs.clear();
                        return left;
                    }
                    const auto& rhs = as_set(right).items;
                    std::vector<Value> next;
                    for (const Value& item : lhs) {
                        if (!set_has(rhs, item)) next.push_back(item);
                    }
                    for (const Value& item : rhs) {
                        if (!set_has(lhs, item)) next.push_back(item);
                    }
                    lhs.swap(next);
                    return left;
                }
                op = 22;
                break;
            default:
                break;
        }
    }
    if (op == 6) return make_bool(values_equal(left, right));
    if (op == 9) return make_bool(!values_equal(left, right));
    if (op == 7) return make_bool(compare_values(left, right) == PartialOrder::Less);
    if (op == 8) return make_bool(compare_values(left, right) == PartialOrder::Greater);
    if (op == 10) {
        const PartialOrder ord = compare_values(left, right);
        return make_bool(ord == PartialOrder::Less || ord == PartialOrder::Equal);
    }
    if (op == 11) {
        const PartialOrder ord = compare_values(left, right);
        return make_bool(ord == PartialOrder::Greater || ord == PartialOrder::Equal);
    }
    if (op == 12 || op == 13) {
        bool found = false;
        switch (right.tag) {
            case Tag::Str:
                if (left.tag != Tag::Str) {
                    throw Error("'in <string>' requires string as left operand");
                }
                found = as_str(right).text.find(as_str(left).text) != std::string::npos;
                break;
            case Tag::List: for (const Value& item : as_list(right).items) found = found || values_equal(item, left); break;
            case Tag::Tuple: for (const Value& item : as_tuple(right).items) found = found || values_equal(item, left); break;
            case Tag::Dict: found = dict_find(as_dict(right), left) != nullptr; break;
            case Tag::Set: for (const Value& item : as_set(right).items) found = found || values_equal(item, left); break;
            case Tag::Range: {
                if (left.tag == Tag::Int || left.tag == Tag::Bool
                    || (left.tag == Tag::Float && std::isfinite(left.f) && std::trunc(left.f) == left.f
                        && left.f >= -9223372036854775808.0 && left.f < 9223372036854775808.0)) {
                    const long long needle = as_int(left);
                    const RangeObj& range = as_range(right);
                    if (range.step > 0) {
                        if (needle >= range.start && needle < range.stop) {
                            const unsigned long long diff =
                                static_cast<unsigned long long>(needle)
                                - static_cast<unsigned long long>(range.start);
                            found = diff % static_cast<unsigned long long>(range.step) == 0;
                        }
                    } else {
                        if (needle <= range.start && needle > range.stop) {
                            const unsigned long long diff =
                                static_cast<unsigned long long>(range.start)
                                - static_cast<unsigned long long>(needle);
                            const unsigned long long ustep = 0ULL - static_cast<unsigned long long>(range.step);
                            found = diff % ustep == 0;
                        }
                    }
                }
                break;
            }
            default: throw Error("'in' is not supported for this value");
        }
        return make_bool(op == 12 ? found : !found);
    }
    if (op == 14 || op == 15) {
        bool identical = false;
        if (left.tag != right.tag) {
            identical = false;  // 0 is None must be False: compare tags first
        } else if (left.tag == Tag::Nil) {
            identical = true;
        } else if (left.tag == Tag::Bool) {
            identical = left.b == right.b;
        } else if (left.tag == Tag::Int) {
            identical = left.i == right.i;
        } else if (left.tag == Tag::Float) {
            identical = left.f == right.f && std::signbit(left.f) == std::signbit(right.f);
        } else {
            identical = left.obj == right.obj;
        }
        return make_bool(op == 14 ? identical : !identical);
    }
    if (op >= 18 && op <= 22) {
        if (op == 21 && left.tag == Tag::Dict && right.tag == Tag::Dict) {
            Value result = make_dict();
            auto& out = as_dict(result);
            for (const auto& entry : as_dict(left).items) {
                dict_set(out, entry.first, entry.second);
            }
            for (const auto& entry : as_dict(right).items) {
                dict_set(out, entry.first, entry.second);
            }
            return result;
        }
        if (left.tag == Tag::Set && right.tag == Tag::Set && (op == 20 || op == 21 || op == 22)) {
            const auto contains = [](const std::vector<Value>& items, const Value& needle) {
                for (const Value& existing : items) {
                    if (values_equal(existing, needle)) {
                        return true;
                    }
                }
                return false;
            };
            const auto& lhs = as_set(left).items;
            const auto& rhs = as_set(right).items;
            Value result = make_set();
            auto& out = as_set(result).items;
            if (op == 20) {
                for (const Value& item : lhs) {
                    if (contains(rhs, item)) {
                        out.push_back(item);
                    }
                }
            } else if (op == 21) {
                out = lhs;
                for (const Value& item : rhs) {
                    if (!contains(out, item)) {
                        out.push_back(item);
                    }
                }
            } else {
                for (const Value& item : lhs) {
                    if (!contains(rhs, item)) {
                        out.push_back(item);
                    }
                }
                for (const Value& item : rhs) {
                    if (!contains(lhs, item)) {
                        out.push_back(item);
                    }
                }
            }
            return result;
        }
        if ((left.tag != Tag::Int && left.tag != Tag::Bool)
            || (right.tag != Tag::Int && right.tag != Tag::Bool)) {
            throw Error("unsupported operands for bitwise operation");
        }
        const long long first = as_int(left);
        const long long second = as_int(right);
        switch (op) {
            case 18:
                if (second < 0) throw Error("negative shift count");
                if (first == 0) return make_int(0);
                if (second >= 64) throw Error("integer shift overflow");
                return make_int(static_cast<long long>(static_cast<unsigned long long>(first) << second));
            case 19:
                if (second < 0) throw Error("negative shift count");
                if (second >= 64) return make_int(first < 0 ? -1 : 0);
                return make_int(first < 0 ? ~((~first) >> second) : (first >> second));
            case 20:
                if (left.tag == Tag::Bool && right.tag == Tag::Bool) return make_bool(left.b && right.b);
                return make_int(first & second);
            case 21:
                if (left.tag == Tag::Bool && right.tag == Tag::Bool) return make_bool(left.b || right.b);
                return make_int(first | second);
            case 22:
                if (left.tag == Tag::Bool && right.tag == Tag::Bool) return make_bool(left.b != right.b);
                return make_int(first ^ second);
            default:
                break;
        }
    }
    if (left.tag == Tag::Str && right.tag == Tag::Str) {
        if (op == 1) {
            return make_str(as_str(left).text + as_str(right).text);
        }
    }
    if (left.tag == Tag::List && right.tag == Tag::List && op == 1) {
        std::vector<Value> merged = as_list(left).items;
        merged.insert(merged.end(), as_list(right).items.begin(), as_list(right).items.end());
        return make_list(merged);
    }
    if ((left.tag == Tag::Str || left.tag == Tag::List)
        && (right.tag == Tag::Int || right.tag == Tag::Bool) && op == 3) {
        const long long count = as_int(right);
        if (left.tag == Tag::Str) {
            std::string text;
            for (long long index = 0; index < count; ++index) {
                text += as_str(left).text;
            }
            return make_str(text);
        }
        std::vector<Value> repeated;
        for (long long index = 0; index < count; ++index) {
            repeated.insert(repeated.end(), as_list(left).items.begin(), as_list(left).items.end());
        }
        return make_list(repeated);
    }
    if (!is_number(left) || !is_number(right)) {
        throw Error("unsupported operands for arithmetic");
    }
    if (left.tag == Tag::Int && right.tag == Tag::Int) {
        const long long first = left.i;
        const long long second = right.i;
        switch (op) {
            case 1: return make_int(checked_add(first, second));
            case 2: return make_int(checked_sub(first, second));
            case 3: return make_int(checked_mul(first, second));
            case 16:
                if (second == 0) throw Error("integer division by zero");
                return make_int(floor_div(first, second));
            case 5:
                if (second == 0) throw Error("integer modulo by zero");
                return make_int(floor_mod(first, second));
            case 17: {
                long long result = 1;
                long long base = first;
                long long exponent = second;
                if (exponent < 0) {
                    if (first == 0) {
                        throw Error("0.0 cannot be raised to a negative power");
                    }
                    return make_float(std::pow(static_cast<double>(first), static_cast<double>(second)));
                }
                while (exponent > 0) {
                    if (exponent & 1) {
                        result = checked_mul(result, base);
                    }
                    exponent >>= 1;
                    if (exponent > 0) {
                        base = checked_mul(base, base);
                    }
                }
                return make_int(result);
            }
            default: break;
        }
    }
    const double first = as_double(left);
    const double second = as_double(right);
    switch (op) {
        case 1: return make_float(first + second);
        case 2: return make_float(first - second);
        case 3: return make_float(first * second);
        case 4:
            if (second == 0.0) throw Error("float division by zero");
            return make_float(first / second);
        case 16:
            if (second == 0.0) throw Error("float floor division by zero");
            return make_float(std::floor(first / second));
        case 5:
            if (second == 0.0) throw Error("float modulo by zero");
            return make_float(first - second * std::floor(first / second));
        case 17:
            return make_float(std::pow(first, second));
        default:
            throw Error("unsupported numeric operation");
    }
}

Value VM::make_iter(const Value& value) {
    auto iterator = std::make_shared<IterObj>();
    switch (value.tag) {
        case Tag::List: iterator->items = as_list(value).items; break;
        case Tag::Tuple: iterator->items = as_tuple(value).items; break;
        case Tag::Str: {
            const std::string& text = as_str(value).text;
            for (std::size_t index = 0; index < text.size();) {
                const std::size_t width = utf8_char_width(text, index);
                iterator->items.push_back(make_str(text.substr(index, width)));
                index += width;
            }
            break;
        }
        case Tag::Dict: for (const auto& item : as_dict(value).items) iterator->items.push_back(item.first); break;
        case Tag::Set: iterator->items = as_set(value).items; break;
        case Tag::Range: {
            const RangeObj& range = as_range(value);
            const unsigned long long count = range_length_u64(range);
            if (count > 10000000ULL) {
                throw Error("range too large to iterate");
            }
            iterator->items.reserve(static_cast<std::size_t>(count));
            for (unsigned long long k = 0; k < count; ++k) {
                const long long item = static_cast<long long>(
                    static_cast<unsigned long long>(range.start)
                    + k * static_cast<unsigned long long>(range.step));
                iterator->items.push_back(make_int(item));
            }
            break;
        }
        default:
            throw Error("value is not iterable");
    }
    Value result;
    result.tag = Tag::Iter;
    result.obj = iterator;
    return result;
}

Value VM::index_value(const Value& container, const Value& key) {
    if (container.tag == Tag::Dict) {
        if (key.tag == Tag::Slice) {
            throw Error("dictionaries cannot be sliced");
        }
        if (const Value* found = dict_find(as_dict(container), key)) {
            return *found;
        }
        throw Error("key not found: " + repr(key));
    }
    if (key.tag == Tag::Slice) {
        std::vector<Value> source;
        if (container.tag == Tag::Str) {
            source = as_iter(make_iter(container)).items;
        } else if (container.tag == Tag::List) {
            source = as_list(container).items;
        } else if (container.tag == Tag::Tuple) {
            source = as_tuple(container).items;
        } else {
            throw Error("this value cannot be sliced");
        }
        std::vector<Value> picked = slice_vector(source, as_slice(key));
        if (container.tag == Tag::Str) {
            std::string text;
            for (const Value& item : picked) {
                text += as_str(item).text;
            }
            return make_str(text);
        }
        return container.tag == Tag::Tuple ? make_tuple(picked) : make_list(picked);
    }
    if (key.tag == Tag::Int || key.tag == Tag::Bool) {
        long long position = as_int(key);
        if (container.tag == Tag::Str || container.tag == Tag::List || container.tag == Tag::Tuple) {
            const long long size = static_cast<long long>(length_of(container));
            if (position < 0) {
                position += size;
            }
            if (position < 0 || position >= size) {
                throw Error("index out of range");
            }
            if (container.tag == Tag::Str) {
                return make_str(utf8_codepoint_at(as_str(container).text, static_cast<std::size_t>(position)));
            }
            return container.tag == Tag::List
                ? as_list(container).items[static_cast<std::size_t>(position)]
                : as_tuple(container).items[static_cast<std::size_t>(position)];
        }
        if (container.tag == Tag::Range) {
            const RangeObj& range = as_range(container);
            const unsigned long long count = range_length_u64(range);
            unsigned long long idx = 0;
            if (position < 0) {
                const unsigned long long neg = 0ULL - static_cast<unsigned long long>(position);
                if (neg > count) {
                    throw Error("range object index out of range");
                }
                idx = count - neg;
            } else {
                idx = static_cast<unsigned long long>(position);
                if (idx >= count) {
                    throw Error("range object index out of range");
                }
            }
            const long long item = static_cast<long long>(
                static_cast<unsigned long long>(range.start)
                + idx * static_cast<unsigned long long>(range.step));
            return make_int(item);
        }
    }
    throw Error("unsupported index operation");
}

void VM::store_index(const Value& container, const Value& key, const Value& value) {
    if (container.tag == Tag::Dict) {
        dict_set(as_dict(container), key, value);
        return;
    }
    if (container.tag == Tag::List) {
        if (key.tag != Tag::Int && key.tag != Tag::Bool) {
            throw Error("list indices must be integers");
        }
        long long position = as_int(key);
        const long long size = static_cast<long long>(as_list(container).items.size());
        if (position < 0) {
            position += size;
        }
        if (position < 0 || position >= size) {
            throw Error("list assignment index out of range");
        }
        as_list(container).items[static_cast<std::size_t>(position)] = value;
        return;
    }
    throw Error("item assignment is not supported for this value");
}

Value VM::call_value(const Value& callable, std::vector<Value> args,
                     std::map<std::string, Value> keywords) {
    if (callable.tag != Tag::Func) {
        throw Error("value is not callable");
    }
    FuncObj& closure = as_func(callable);
    std::vector<Value> locals = bind(closure, args, keywords);
    const auto found = program_.funcs.find(closure.func_id);
    if (found == program_.funcs.end()) {
        throw Error("undefined user function " + std::to_string(closure.func_id));
    }
    push_frame(closure.func_id, std::move(locals), ip_ + 1, closure.cells);
    ip_ = found->second.first;
    return make_nil();
}

std::vector<Value> VM::bind(const FuncObj& closure, const std::vector<Value>& positional,
                            const std::map<std::string, Value>& keywords) {
    if (closure.positional_count < 0) {  // legacy MAKE_CLOSURE
        if (!keywords.empty()) {
            throw Error("keyword arguments are unavailable for this closure");
        }
        if (static_cast<long long>(positional.size()) != closure.legacy_arg_count) {
            throw Error("wrong number of arguments");
        }
        return positional;
    }
    const long long positional_count = closure.positional_count;
    if (closure.vararg_name.empty() && static_cast<long long>(positional.size()) > positional_count) {
        throw Error("too many positional arguments");
    }
    std::vector<Value> bound(closure.params.size());
    std::vector<char> assigned(closure.params.size(), 0);
    const long long assigned_positional =
        std::min(static_cast<long long>(positional.size()), positional_count);
    for (long long index = 0; index < assigned_positional; ++index) {
        bound[static_cast<std::size_t>(index)] = positional[static_cast<std::size_t>(index)];
        assigned[static_cast<std::size_t>(index)] = 1;
    }
    std::map<std::string, Value> extra;
    for (const auto& keyword : keywords) {
        std::size_t index = 0;
        while (index < closure.params.size() && closure.params[index] != keyword.first) {
            ++index;
        }
        if (index == closure.params.size()) {
            if (closure.kwarg_name.empty()) {
                throw Error("unexpected keyword argument '" + keyword.first + "'");
            }
            extra[keyword.first] = keyword.second;
            continue;
        }
        if (static_cast<long long>(index) < closure.positional_only_count) {
            if (closure.kwarg_name.empty()) {
                throw Error("positional-only argument passed as keyword");
            }
            extra[keyword.first] = keyword.second;
            continue;
        }
        if (assigned[index]) {
            throw Error("multiple values for argument '" + keyword.first + "'");
        }
        bound[index] = keyword.second;
        assigned[index] = 1;
    }
    for (std::size_t index = 0; index < closure.params.size(); ++index) {
        if (!assigned[index]) {
            const auto found = closure.defaults.find(closure.params[index]);
            if (found == closure.defaults.end()) {
                throw Error("missing required argument '" + closure.params[index] + "'");
            }
            bound[index] = found->second;
        }
    }
    std::vector<Value> locals_result = bound;
    if (!closure.vararg_name.empty()) {
        std::vector<Value> rest;
        for (std::size_t index = static_cast<std::size_t>(assigned_positional);
             index < positional.size(); ++index) {
            rest.push_back(positional[index]);
        }
        locals_result.push_back(make_tuple(rest));
    }
    if (!closure.kwarg_name.empty()) {
        Value mapping = make_dict();
        for (const auto& item : extra) {
            dict_set(as_dict(mapping), make_str(item.first), item.second);
        }
        locals_result.push_back(mapping);
    }
    return locals_result;
}

Value VM::make_closure(const Instr& instr) {
    auto closure = std::make_shared<FuncObj>();
    closure->func_id = instr.args.at(0);
    const long long cell_count = instr.args.at(1);
    const long long positional_only_count = instr.args.at(2);
    const long long positional_count = instr.args.at(3);
    const long long keyword_only_count = instr.args.at(4);
    const long long positional_defaults = instr.args.at(5);
    const long long keyword_defaults = instr.args.at(6);
    const long long flags = instr.args.at(7);

    if (cell_count < 0 || positional_only_count < 0 || positional_count < 0
        || keyword_only_count < 0 || positional_defaults < 0 || keyword_defaults < 0
        || flags < 0) {
        throw Error("invalid negative closure metadata");
    }
    if ((flags & ~(kClosureFlagVarargs | kClosureFlagKwargs | kClosureFlagLegacy)) != 0) {
        throw Error("invalid closure flags");
    }

    if ((flags & kClosureFlagLegacy) != 0) {
        closure->legacy_arg_count = positional_count;
        closure->cells = pop_values(cell_count);
        Value result;
        result.tag = Tag::Func;
        result.obj = closure;
        return result;
    }

    if (positional_only_count > positional_count) {
        throw Error("positional_only_count exceeds positional_count");
    }
    if (positional_defaults > positional_count) {
        throw Error("positional_defaults exceeds positional_count");
    }
    if (keyword_defaults > keyword_only_count) {
        throw Error("keyword_defaults exceeds keyword_only_count");
    }
    const long long total_params = checked_add(positional_count, keyword_only_count);

    closure->positional_only_count = positional_only_count;
    const bool has_varargs = (flags & kClosureFlagVarargs) != 0;
    const bool has_kwargs = (flags & kClosureFlagKwargs) != 0;
    if (has_kwargs) {
        closure->kwarg_name = name(require_int_id(pop(), "MAKE_CLOSURE"));
    }
    if (has_varargs) {
        closure->vararg_name = name(require_int_id(pop(), "MAKE_CLOSURE"));
    }
    for (long long index = 0; index < keyword_defaults; ++index) {
        Value value = pop();
        const long long name_id = require_int_id(pop(), "MAKE_CLOSURE");
        closure->defaults[name(name_id)] = value;
    }
    std::vector<Value> defaults = pop_values(positional_defaults);
    std::vector<std::string> parameters;
    parameters.reserve(static_cast<std::size_t>(total_params));
    for (long long index = 0; index < total_params; ++index) {
        parameters.push_back(name(require_int_id(pop(), "MAKE_CLOSURE")));
    }
    std::reverse(parameters.begin(), parameters.end());
    closure->params = parameters;
    closure->positional_count = positional_count;
    for (long long index = 0; index < positional_defaults; ++index) {
        const std::size_t parameter_index =
            static_cast<std::size_t>(positional_count - positional_defaults + index);
        closure->defaults[parameters[parameter_index]] = defaults[static_cast<std::size_t>(index)];
    }
    // Free cells were pushed first, so they are popped last.
    closure->cells = pop_values(cell_count);
    Value result;
    result.tag = Tag::Func;
    result.obj = closure;
    return result;
}

void VM::set_program_arguments(const std::string& path, const std::vector<std::string>& arguments) {
    std::vector<Value> argv;
    argv.push_back(make_str(path));
    for (const std::string& argument : arguments) {
        argv.push_back(make_str(argument));
    }
    globals_["__file__"] = make_str(path);
    globals_["__argv__"] = make_list(argv);
}

Value VM::run() {
    Value return_value;
    while (ip_ >= 0 && ip_ < static_cast<long long>(program_.instrs.size())) {
        const Instr& instr = program_.instrs[static_cast<std::size_t>(ip_)];
        switch (instr.op) {
            case 0:  // NOP
                ++ip_;
                break;
            case 1:  // PUSH_INT
                push(make_int(instr.args.at(0)));
                ++ip_;
                break;
            case 15: {  // PUSH_STR
                std::string text;
                for (std::size_t index = 1; index < instr.args.size(); ++index) {
                    append_utf8(text, static_cast<std::uint32_t>(instr.args[index]));
                }
                push(make_str(text));
                ++ip_;
                break;
            }
            case 18:  // PUSH_NONE
                push(make_nil());
                ++ip_;
                break;
            case 4: {  // LOAD_GLOBAL
                const auto found = globals_.find(name(instr.args.at(0)));
                if (found == globals_.end()) {
                    throw Error("undefined global " + name(instr.args.at(0)));
                }
                push(found->second);
                ++ip_;
                break;
            }
            case 5:  // STORE_GLOBAL
                globals_[name(instr.args.at(0))] = pop();
                ++ip_;
                break;
            case 6:  // OP
                {
                    Value right = pop();
                    Value left = pop();
                    push(binary(static_cast<int>(instr.args.at(0)), left, right));
                }
                ++ip_;
                break;
            case 34: {  // UNARY_INVERT
                Value operand = pop();
                if (operand.tag == Tag::Int) {
                    push(make_int(~operand.i));
                } else if (operand.tag == Tag::Bool) {
                    push(make_int(~(operand.b ? 1LL : 0LL)));
                } else {
                    throw Error("bad operand type for unary ~");
                }
                ++ip_;
                break;
            }
            case 13: {  // STACK
                const long long which = instr.args.at(0);
                if (which == 1) {
                    if (stack_.empty()) throw Error("dup requires 1 value");
                    push(stack_.back());
                } else if (which == 2) {
                    Value first = pop();
                    Value second = pop();
                    push(first);
                    push(second);
                } else if (which == 3) {
                    if (stack_.empty()) throw Error("drop requires 1 value");
                    stack_.pop_back();
                } else if (which == 4) {
                    if (stack_.size() < 2) throw Error("over requires 2 values");
                    push(stack_[stack_.size() - 2]);
                } else if (which == 5) {
                    Value third = pop();
                    Value second = pop();
                    Value first = pop();
                    push(second);
                    push(third);
                    push(first);
                } else {
                    throw Error("unsupported stack operation");
                }
                ++ip_;
                break;
            }
            case 10:  // JMP
                ip_ = instr.args.at(0);
                break;
            case 11:  // JZ
                ip_ = truthy(pop()) ? ip_ + 1 : instr.args.at(0);
                break;
            case 12:  // JNZ
                ip_ = truthy(pop()) ? instr.args.at(0) : ip_ + 1;
                break;
            case 7: {  // CALL_USER
                const long long func_id = instr.args.at(0);
                std::vector<Value> args = pop_values(instr.args.at(1));
                const auto found = program_.funcs.find(func_id);
                if (found == program_.funcs.end()) {
                    throw Error("undefined function " + std::to_string(func_id));
                }
                push_frame(func_id, std::move(args), ip_ + 1, {});
                ip_ = found->second.first;
                break;
            }
            case 8: {  // CALL_BUILTIN
                const long long func_id = instr.args.at(0);
                std::vector<Value> args = pop_values(instr.args.at(1));
                push(call_builtin(func_id, std::move(args), {}));
                ++ip_;
                break;
            }
            case 38: {  // CALL_BUILTIN_KW
                const long long func_id = instr.args.at(0);
                std::vector<Value> positional = pop_values(instr.args.at(1));
                std::map<std::string, Value> keywords = pop_keywords(instr.args.at(2));
                push(call_builtin(func_id, std::move(positional), std::move(keywords)));
                ++ip_;
                break;
            }
            case 35: {  // CALL_OBJ
                std::vector<Value> args = pop_values(instr.args.at(0));
                Value callable = pop();
                if (callable.tag == Tag::Func) {
                    call_value(callable, std::move(args), {});
                } else {
                    throw Error("value is not callable");
                }
                break;
            }
            case 36: {  // CALL_OBJ_KW (keywords pushed on top of positional args)
                std::map<std::string, Value> keywords = pop_keywords(instr.args.at(1));
                std::vector<Value> args = pop_values(instr.args.at(0));
                Value callable = pop();
                call_value(callable, std::move(args), std::move(keywords));
                break;
            }
            case 37: {  // CALL_OBJ_EX
                Value keyword_object = pop();
                Value positional_object = pop();
                Value callable = pop();
                std::vector<Value> args = as_iter(make_iter(positional_object)).items;
                std::map<std::string, Value> keywords;
                for (const auto& item : as_dict(keyword_object).items) {
                    keywords[as_str(item.first).text] = item.second;
                }
                call_value(callable, std::move(args), std::move(keywords));
                break;
            }
            case 39: {  // CALL_BUILTIN_EX
                Value keyword_object = pop();
                Value positional_object = pop();
                std::vector<Value> args = as_iter(make_iter(positional_object)).items;
                std::map<std::string, Value> keywords;
                for (const auto& item : as_dict(keyword_object).items) {
                    keywords[as_str(item.first).text] = item.second;
                }
                push(call_builtin(instr.args.at(0), std::move(args), std::move(keywords)));
                ++ip_;
                break;
            }
            case 9: {  // CALL_METHOD
                std::vector<Value> args = pop_values(instr.args.at(1));
                Value receiver = pop();
                push(call_method(name(instr.args.at(0)), receiver, std::move(args)));
                ++ip_;
                break;
            }
            case 19:  // GET_ATTR
                throw Error("attribute access is not supported by the native runner");
            case 14: {  // INDEX
                Value key = pop();
                Value container = pop();
                push(index_value(container, key));
                ++ip_;
                break;
            }
            case 21: {  // STORE_INDEX
                Value key = pop();
                Value container = pop();
                Value value = pop();
                store_index(container, key, value);
                ++ip_;
                break;
            }
            case 20:  // STORE_ATTR
                throw Error("attribute assignment is not supported by the native runner");
            case 24:  // BUILD_LIST
                push(make_list(pop_values(instr.args.at(0))));
                ++ip_;
                break;
            case 25:  // BUILD_TUPLE
                push(make_tuple(pop_values(instr.args.at(0))));
                ++ip_;
                break;
            case 26: {  // BUILD_DICT
                const long long pairs = instr.args.at(0);
                if (pairs < 0) {
                    throw Error("negative dict size");
                }
                std::vector<Value> flat = pop_values(checked_mul(pairs, 2));
                Value dict = make_dict();
                for (std::size_t index = 0; index + 1 < flat.size(); index += 2) {
                    dict_set(as_dict(dict), flat[index], flat[index + 1]);
                }
                push(dict);
                ++ip_;
                break;
            }
            case 27: {  // BUILD_SET
                std::vector<Value> items = pop_values(instr.args.at(0));
                Value set = make_set();
                for (const Value& item : items) {
                    bool seen = false;
                    for (const Value& existing : as_set(set).items) {
                        if (values_equal(existing, item)) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        as_set(set).items.push_back(item);
                    }
                }
                push(set);
                ++ip_;
                break;
            }
            case 29: {  // CONCAT
                std::vector<Value> values = pop_values(instr.args.at(0));
                if (values.empty()) {
                    push(make_str(""));
                    ++ip_;
                    break;
                }
                const Tag kind = values[0].tag;
                for (const Value& value : values) {
                    if (value.tag != kind) {
                        throw Error("CONCAT requires homogeneous types");
                    }
                }
                if (kind == Tag::Str) {
                    std::string text;
                    for (const Value& value : values) {
                        text += as_str(value).text;
                    }
                    push(make_str(text));
                } else if (kind == Tag::List || kind == Tag::Tuple) {
                    std::vector<Value> merged;
                    for (const Value& value : values) {
                        const std::vector<Value>& items = kind == Tag::List
                            ? as_list(value).items : as_tuple(value).items;
                        merged.insert(merged.end(), items.begin(), items.end());
                    }
                    push(kind == Tag::List ? make_list(merged) : make_tuple(merged));
                } else {
                    throw Error("CONCAT requires strings, lists or tuples");
                }
                ++ip_;
                break;
            }
            case 17: {  // DEF
                const auto found = program_.funcs.find(instr.args.at(0));
                ip_ = found == program_.funcs.end() ? ip_ + 1 : found->second.second;
                break;
            }
            case 16: {  // RET
                Value value = pop();
                if (frames_.empty()) {
                    return value;
                }
                const long long return_ip = frames_.back().return_ip;
                const std::size_t return_stack_depth = frames_.back().stack_depth;
                frames_.pop_back();
                if (stack_.size() > return_stack_depth) {
                    stack_.resize(return_stack_depth);
                }
                push(value);
                ip_ = return_ip;
                break;
            }
            case 2: {  // LOAD_LOCAL
                if (frames_.empty()) throw Error("LOAD_LOCAL outside function");
                Frame& frame = frames_.back();
                const long long raw_slot = instr.args.at(0);
                if (raw_slot < 0) throw Error("negative local slot");
                const std::size_t slot = static_cast<std::size_t>(raw_slot);
                if (slot >= frame.locals.size() || !frame.initialized[slot]) {
                    throw Error("undefined local slot " + std::to_string(slot));
                }
                const Value& local = frame.locals[slot];
                if (local.tag == Tag::Cell) {
                    CellObj& cell = as_cell(local);
                    if (!cell.initialized) {
                        throw Error("undefined local slot " + std::to_string(slot));
                    }
                    push(cell.value);
                } else {
                    push(local);
                }
                ++ip_;
                break;
            }
            case 3: {  // STORE_LOCAL
                if (frames_.empty()) throw Error("STORE_LOCAL outside function");
                Frame& frame = frames_.back();
                const long long raw_slot = instr.args.at(0);
                if (raw_slot < 0 || raw_slot > 1000000) throw Error("invalid local slot");
                const std::size_t slot = static_cast<std::size_t>(raw_slot);
                while (frame.locals.size() <= slot) {
                    frame.locals.push_back(make_nil());
                    frame.initialized.push_back(0);
                }
                Value value = pop();
                if (frame.initialized[slot] && frame.locals[slot].tag == Tag::Cell) {
                    CellObj& cell = as_cell(frame.locals[slot]);
                    cell.value = value;
                    cell.initialized = true;
                } else {
                    frame.locals[slot] = value;
                }
                frame.initialized[slot] = 1;
                ++ip_;
                break;
            }
            case 41: {  // CELLIFY
                if (frames_.empty()) throw Error("CELLIFY outside function");
                Frame& frame = frames_.back();
                const long long raw_slot = instr.args.at(0);
                if (raw_slot < 0 || raw_slot > 1000000) throw Error("invalid local slot");
                const std::size_t slot = static_cast<std::size_t>(raw_slot);
                while (frame.locals.size() <= slot) {
                    frame.locals.push_back(make_nil());
                    frame.initialized.push_back(0);
                }
                if (frame.locals[slot].tag != Tag::Cell) {
                    auto cell = std::make_shared<CellObj>();
                    cell->value = frame.locals[slot];
                    cell->initialized = frame.initialized[slot] != 0;
                    Value wrapped;
                    wrapped.tag = Tag::Cell;
                    wrapped.obj = cell;
                    frame.locals[slot] = wrapped;
                }
                frame.initialized[slot] = 1;
                ++ip_;
                break;
            }
            case 42: {  // LOAD_CELL_REF
                if (frames_.empty()) throw Error("LOAD_CELL_REF outside function");
                Frame& frame = frames_.back();
                const long long raw_slot = instr.args.at(0);
                if (raw_slot < 0) throw Error("negative local slot");
                const std::size_t slot = static_cast<std::size_t>(raw_slot);
                if (slot >= frame.locals.size() || frame.locals[slot].tag != Tag::Cell) {
                    throw Error("local slot is not a cell");
                }
                push(frame.locals[slot]);
                ++ip_;
                break;
            }
            case 43: {  // LOAD_DEREF
                if (frames_.empty()) throw Error("LOAD_DEREF outside function");
                const long long raw_index = instr.args.at(0);
                if (raw_index < 0) throw Error("negative closure cell index");
                const std::size_t index = static_cast<std::size_t>(raw_index);
                const std::vector<Value>& cells = frames_.back().cells;
                if (index >= cells.size()) {
                    throw Error("undefined closure cell");
                }
                push(cells[index]);
                ++ip_;
                break;
            }
            case 22:  // GET_ITER
                push(make_iter(pop()));
                ++ip_;
                break;
            case 23: {  // FOR_ITER
                if (stack_.empty()) throw Error("stack underflow while iterating");
                IterObj& iterator = as_iter(stack_.back());
                if (iterator.position < iterator.items.size()) {
                    push(iterator.items[iterator.position++]);
                    ++ip_;
                } else {
                    stack_.pop_back();
                    ip_ = instr.args.at(0);
                }
                break;
            }
            case 30: {  // UNPACK_SEQUENCE
                Value value = pop();
                std::vector<Value> items = as_iter(make_iter(value)).items;
                if (static_cast<long long>(items.size()) != instr.args.at(0)) {
                    throw Error("cannot unpack " + std::to_string(items.size()) + " values into "
                        + std::to_string(instr.args.at(0)) + " targets");
                }
                for (std::size_t index = items.size(); index > 0; --index) {
                    push(items[index - 1]);
                }
                ++ip_;
                break;
            }
            case 40:  // MAKE_CLOSURE
                push(make_closure(instr));
                ++ip_;
                break;
            case 31: {  // LIST_EXTEND
                Value iterable = pop();
                Value target = pop();
                if (target.tag != Tag::List) throw Error("LIST_EXTEND target must be a list");
                std::vector<Value> items = as_iter(make_iter(iterable)).items;
                as_list(target).items.insert(as_list(target).items.end(), items.begin(), items.end());
                push(target);
                ++ip_;
                break;
            }
            case 32: {  // DICT_MERGE
                Value mapping = pop();
                Value target = pop();
                if (target.tag != Tag::Dict) throw Error("DICT_MERGE target must be a dict");
                if (mapping.tag != Tag::Dict) throw Error("argument after ** must be a mapping");
                const auto snapshot = as_dict(mapping).items;
                for (const auto& item : snapshot) {
                    if (item.first.tag != Tag::Str) throw Error("keywords must be strings");
                    if (dict_find(as_dict(target), item.first)) {
                        throw Error("duplicate keyword argument");
                    }
                    dict_set(as_dict(target), item.first, item.second);
                }
                push(target);
                ++ip_;
                break;
            }
            case 33: {  // DICT_UPDATE
                Value mapping = pop();
                Value target = pop();
                if (target.tag != Tag::Dict) throw Error("DICT_UPDATE target must be a dict");
                if (mapping.tag != Tag::Dict) throw Error("argument after ** must be a mapping");
                const auto snapshot = as_dict(mapping).items;
                for (const auto& item : snapshot) {
                    dict_set(as_dict(target), item.first, item.second);
                }
                push(target);
                ++ip_;
                break;
            }
            case 28: {  // BUILD_SLICE
                auto slice = std::make_shared<SliceObj>();
                slice->step = pop();
                slice->upper = pop();
                slice->lower = pop();
                Value result;
                result.tag = Tag::Slice;
                result.obj = slice;
                push(result);
                ++ip_;
                break;
            }
            case 48:  // HALT
                return stack_.empty() ? make_nil() : pop();
            default:
                throw Error("unsupported opcode " + std::to_string(instr.op));
        }
    }
    return return_value;
}

}  // namespace

// Shared entry point: decode `text` and run it.  Kept outside the file-reading
// main so that an embedded build (see native/embed.py) can reuse it verbatim.
int spvm_run_text_with_error_global(const std::string& text, const std::string& path,
                                    const std::vector<std::string>& arguments,
                                    const std::string& error_global) {
    try {
        Program program = decode(tokenize(text));
        if (program.names.empty()) {
            std::ifstream sidecar(sidecar_path(path), std::ios::binary);
            if (sidecar) {
                std::ostringstream buffer;
                buffer << sidecar.rdbuf();
                program.names = parse_name_json(buffer.str());
            }
        }
        VM vm(std::move(program));
        vm.set_program_arguments(path, arguments);
        vm.run();
        if (!error_global.empty() && vm.global_is_nonzero(error_global)) {
            return 1;
        }
        return 0;
    } catch (const Error& error) {
        std::fprintf(stderr, "spvm: %s\n", error.what());
        return 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "spvm: %s\n", error.what());
        return 1;
    }
}

int spvm_run_text(const std::string& text, const std::string& path,
                  const std::vector<std::string>& arguments) {
    return spvm_run_text_with_error_global(text, path, arguments, "");
}

#ifndef SPVM_NO_MAIN
int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: spvm PROGRAM.sp [ARG ...]\n");
        return 2;
    }
    try {
        const std::string path = argv[1];
        std::vector<std::string> arguments;
        for (int index = 2; index < argc; ++index) {
            arguments.push_back(argv[index]);
        }
        return spvm_run_text(read_file(path), path, arguments);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "spvm: %s\n", error.what());
        return 1;
    }
}
#endif
