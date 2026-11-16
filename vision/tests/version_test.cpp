#include "vaultgate/vision/version.hpp"

#include <algorithm>
#include <string_view>

#include <gtest/gtest.h>

namespace {

TEST(VersionTest, IsSemantic) {
  const std::string_view version = vaultgate::vision::version();
  ASSERT_FALSE(version.empty());
  EXPECT_EQ(std::ranges::count(version, '.'), 2);
  EXPECT_TRUE(
      std::ranges::all_of(version, [](char c) { return c == '.' || (c >= '0' && c <= '9'); }));
}

}  // namespace
