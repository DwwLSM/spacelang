// =============================================================================
// Emscripten WebAssembly Entry Point: wasm/spvm_wasm.cpp
//
// Exposes SpaceLang's unified 49-opcode C++20 standalone VM (`csrc/sp_standalone_vm.hpp`)
// over a minimal C ABI (`malloc`/`free` UTF-8 JSON buffers) with zero Embind
// bloat. Compiles to `spacelang/opt_sp/static/wasm/spacelang_vm.{mjs,wasm}` for
// both browser Web Workers (`wasm-worker.js`) and Node.js smoke/benchmarks.
// =============================================================================

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <string_view>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#else
#define EMSCRIPTEN_KEEPALIVE
#endif

#include "sp_standalone_vm.hpp"

namespace {

constexpr const char* kOomErrorJson =
    "{\"ok\":false,\"error\":\"MemoryError: out of memory\",\"fallback_reason\":null}";
constexpr const char* kUnknownErrorJson =
    "{\"ok\":false,\"error\":\"RuntimeError: unexpected internal exception\",\"fallback_reason\":null}";

char* copy_bytes_noexcept(const char* data, std::size_t size) noexcept {
    char* ptr = static_cast<char*>(std::malloc(size + 1));
    if (ptr == nullptr) return nullptr;
    if (size > 0) {
        std::memcpy(ptr, data, size);
    }
    ptr[size] = '\0';
    return ptr;
}

char* copy_to_heap(const std::string& text) noexcept {
    return copy_bytes_noexcept(text.data(), text.size());
}

char* copy_cstr_noexcept(const char* text) noexcept {
    if (text == nullptr) return nullptr;
    return copy_bytes_noexcept(text, std::strlen(text));
}

template <typename Fn>
char* guard_wasm_call(Fn&& fn) noexcept {
    try {
        return copy_to_heap(fn());
    } catch (const std::bad_alloc&) {
        return copy_cstr_noexcept(kOomErrorJson);
    } catch (const std::exception& ex) {
        try {
            sp::JsonWriter jw(128);
            jw.raw("{\"ok\":false,\"error\":");
            jw.str_val(ex.what() != nullptr ? std::string_view(ex.what()) : std::string_view("RuntimeError"));
            jw.raw(",\"fallback_reason\":null}");
            return copy_to_heap(jw.take());
        } catch (...) {
            return copy_cstr_noexcept(kOomErrorJson);
        }
    } catch (...) {
        return copy_cstr_noexcept(kUnknownErrorJson);
    }
}

std::string_view safe_sv(const char* s) noexcept {
    return s != nullptr ? std::string_view(s) : std::string_view{};
}

std::uint64_t decode_max_steps(double raw, std::uint64_t default_val) noexcept {
    if (!(raw > 0.0) || raw > 9007199254740991.0) return default_val;
    return static_cast<std::uint64_t>(raw);
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
const char* sp_version() noexcept {
    return "2.0-wasm";
}

EMSCRIPTEN_KEEPALIVE
void sp_free(void* ptr) noexcept {
    std::free(ptr);
}

EMSCRIPTEN_KEEPALIVE
char* sp_run_json(const char* source, const char* mode, double max_steps) noexcept {
    return guard_wasm_call([&]() {
        const std::uint64_t limit = decode_max_steps(max_steps, sp::DEFAULT_RUN_MAX_STEPS);
        return sp::vm_run_json(safe_sv(source), safe_sv(mode), limit);
    });
}

EMSCRIPTEN_KEEPALIVE
char* sp_trace_json(const char* source, const char* mode, double max_steps) noexcept {
    return guard_wasm_call([&]() {
        const std::uint64_t limit = decode_max_steps(max_steps, sp::DEFAULT_TRACE_MAX_STEPS);
        return sp::vm_trace_json(safe_sv(source), safe_sv(mode), limit);
    });
}

EMSCRIPTEN_KEEPALIVE
char* sp_trace_open_json(
    const char* source,
    const char* mode,
    double max_steps,
    std::uint32_t rng_seed
) noexcept {
    return guard_wasm_call([&]() {
        const std::uint64_t limit = decode_max_steps(max_steps, sp::DEFAULT_TRACE_MAX_STEPS);
        return sp::vm_trace_open_json(safe_sv(source), safe_sv(mode), limit, static_cast<std::uint64_t>(rng_seed));
    });
}

EMSCRIPTEN_KEEPALIVE
char* sp_trace_step_json(std::uint32_t session_id, std::uint32_t step_index) noexcept {
    return guard_wasm_call([&]() {
        return sp::vm_trace_step_json(static_cast<std::uint64_t>(session_id), static_cast<std::uint64_t>(step_index));
    });
}

EMSCRIPTEN_KEEPALIVE
char* sp_trace_close_json() noexcept {
    return guard_wasm_call([&]() {
        return sp::vm_trace_close_json();
    });
}

EMSCRIPTEN_KEEPALIVE
char* sp_convert_json(const char* source, const char* src_kind) noexcept {
    return guard_wasm_call([&]() {
        return sp::vm_convert_json(safe_sv(source), safe_sv(src_kind));
    });
}

EMSCRIPTEN_KEEPALIVE
char* sp_annotate_json(const char* spasm_src) noexcept {
    return guard_wasm_call([&]() {
        return sp::vm_annotate_json(safe_sv(spasm_src));
    });
}

}  // extern "C"
