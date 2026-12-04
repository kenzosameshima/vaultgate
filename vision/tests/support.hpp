#pragma once

// Helpers shared by the C++ tests: the repository root, the shared vectors and the
// documented procedural image they are built on.

#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

namespace vaultgate::vision::testing {

inline const std::filesystem::path kRepo = VAULTGATE_REPO_ROOT;

inline nlohmann::json load_json(const std::filesystem::path& path) {
  std::ifstream stream(path);
  return nlohmann::json::parse(stream);
}

inline nlohmann::json vision_vectors() {
  return load_json(kRepo / "proto" / "testdata" / "vision.json");
}

// The documented procedural image of the vectors: pixel (x, y) in BGR is
// ((7x + 13y + s) mod 256, (3x + 5y + (xy mod 17) + s) mod 256, (x + 2y + 3s) mod 256).
inline cv::Mat pattern(int width, int height, int seed) {
  cv::Mat image(height, width, CV_8UC3);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      image.at<cv::Vec3b>(y, x) =
          cv::Vec3b(static_cast<uchar>((7 * x + 13 * y + seed) % 256),
                    static_cast<uchar>((3 * x + 5 * y + (x * y) % 17 + seed) % 256),
                    static_cast<uchar>((x + 2 * y + 3 * seed) % 256));
    }
  }
  return image;
}

}  // namespace vaultgate::vision::testing
