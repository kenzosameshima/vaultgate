#pragma once

#include <string_view>

namespace vaultgate::vision {

/// Semantic version of the vision service library ("major.minor.patch").
[[nodiscard]] std::string_view version() noexcept;

}  // namespace vaultgate::vision
