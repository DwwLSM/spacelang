#pragma once

#include <cstdint>
#include <type_traits>

namespace spacelang {

// Loaded representation of a v1 Core IR instruction prior to load-time lowering.
struct CoreInstr {
    std::uint8_t op = 0;
    std::int32_t line = 0;
    std::int64_t arg0 = 0;
    std::int64_t arg1 = 0;
};

// Internal 16-byte cache-line-aligned execution instruction produced at VM load
// time. Exactly 4 instructions fit per 64-byte cache line with zero split loads
// and inline 64-bit immediates / borrowed PyObject* pointers.
struct alignas(16) ExecInstr {
    std::uint8_t op = 0;
    std::uint8_t aux = 0;
    std::uint16_t a = 0;
    union Mid {
        std::uint32_t u32;
        std::int32_t i32;
        struct {
            std::uint16_t b;
            std::uint16_t c;
        } pair;
        constexpr Mid() noexcept : u32(0) {}
    } mid;
    union Imm {
        std::int64_t i64;
        double f64;
        void* ptr;
        struct {
            std::int32_t x;
            std::int32_t y;
        } targets;
        constexpr Imm() noexcept : i64(0) {}
    } imm;
};

static_assert(sizeof(ExecInstr) == 16, "ExecInstr must be exactly 16 bytes");
static_assert(alignof(ExecInstr) == 16, "ExecInstr must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<ExecInstr>, "ExecInstr must be trivially copyable");

// Cold exception/diagnostic metadata stored parallel to ExecInstr streams.
struct DebugMeta {
    std::int32_t line = 0;
    std::int32_t core_ip = 0;
};

}  // namespace spacelang
