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
#include <string>
#include <string_view>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#else
#define EMSCRIPTEN_KEEPALIVE
#endif

#include "sp_standalone_vm.hpp"

namespace {

char* copy_to_heap(const std::string& text) noexcept {
    char* ptr = static_cast<char*>(std::malloc(text.size() + 1));
    if (ptr == nullptr) return nullptr;
    if (!text.empty()) {
        std::memcpy(ptr, text.data(), text.size());
    }
    ptr[text.size()] = '\0';
    return ptr;
}

std::string_view safe_sv(const char* s) noexcept {
    return s != nullptr ? std::string_view(s) : std::string_view{};
}

}  // namespace

namespace {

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
char* sp_run_json(const char* source, const char* mode, double max_steps) {
    const std::uint64_t limit = decode_max_steps(max_steps, sp::DEFAULT_RUN_MAX_STEPS);
    return copy_to_heap(sp::vm_run_json(safe_sv(source), safe_sv(mode), limit));
}

EMSCRIPTEN_KEEPALIVE
char* sp_trace_json(const char* source, const char* mode, double max_steps) {
    const std::uint64_t limit = decode_max_steps(max_steps, sp::DEFAULT_TRACE_MAX_STEPS);
    return copy_to_heap(sp::vm_trace_json(safe_sv(source), safe_sv(mode), limit));
}

EMSCRIPTEN_KEEPALIVE
char* sp_trace_open_json(
    const char* source,
    const char* mode,
    double max_steps,
    std::uint32_t rng_seed
) {
    const std::uint64_t limit = decode_max_steps(max_steps, sp::DEFAULT_TRACE_MAX_STEPS);
    return copy_to_heap(sp::vm_trace_open_json(safe_sv(source), safe_sv(mode), limit, static_cast<std::uint64_t>(rng_seed)));
}

EMSCRIPTEN_KEEPALIVE
char* sp_trace_step_json(std::uint32_t session_id, std::uint32_t step_index) {
    return copy_to_heap(sp::vm_trace_step_json(static_cast<std::uint64_t>(session_id), static_cast<std::uint64_t>(step_index)));
}

EMSCRIPTEN_KEEPALIVE
char* sp_trace_close_json() {
    return copy_to_heap(sp::vm_trace_close_json());
}

EMSCRIPTEN_KEEPALIVE
char* sp_convert_json(const char* source, const char* src_kind) {
    return copy_to_heap(sp::vm_convert_json(safe_sv(source), safe_sv(src_kind)));
}

EMSCRIPTEN_KEEPALIVE
char* sp_annotate_json(const char* spasm_src) {
    return copy_to_heap(sp::vm_annotate_json(safe_sv(spasm_src)));
}

}  // extern "C"
