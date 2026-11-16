#include "vaultgate/vision/version.hpp"

#include <string_view>

namespace vaultgate::vision {

std::string_view version() noexcept { return VAULTGATE_VISION_VERSION; }

}  // namespace vaultgate::vision
