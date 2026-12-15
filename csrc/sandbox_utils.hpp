#pragma once

#include <string>

namespace spacelang {

inline bool is_dunder_name(const std::string& attr_name) noexcept {
    return attr_name.size() >= 2 && attr_name[0] == '_' && attr_name[1] == '_';
}

}  // namespace spacelang
