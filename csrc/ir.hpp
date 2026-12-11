#pragma once

#include <cstdint>

namespace spacelang {

struct Instr {
    std::uint8_t op = 0;
    std::int32_t line = 0;
    std::int64_t arg0 = 0;
    std::int64_t arg1 = 0;
};

static_assert(sizeof(Instr) <= 24, "CompiledInstr must remain compact (<= 24 bytes)");

}  // namespace spacelang
