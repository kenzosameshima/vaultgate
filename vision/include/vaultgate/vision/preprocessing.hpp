#pragma once

// Phase 2 (photometric preprocessing), ported from py/src/vaultgate/pipeline/preprocessing.py:
// gamma correction, edge-preserving denoising and CLAHE on the luminance. Steps run in order
// on the whole frame before detection and, separately configured, on the aligned face before
// the embedder. Geometric alignment lives in pipeline.hpp (FaceAligner).

#include <cstdint>
#include <variant>
#include <vector>

#include <opencv2/core.hpp>

namespace vaultgate::vision {

// Power-law intensity mapping; gamma > 1 brightens, gamma < 1 darkens.
struct GammaStep {
  double gamma = 1.0;
};

// Bilateral filter or non-local means; `strength` is the filter strength of the YAML.
struct DenoiseStep {
  enum class Method : std::uint8_t { kBilateral, kNlMeans };
  Method method = Method::kBilateral;
  double strength = 5.0;
};

// Contrast-limited adaptive histogram equalization on the L channel of Lab.
struct ClaheStep {
  double clip_limit = 2.0;
  int tile_grid = 8;
};

using PreprocessingStep = std::variant<GammaStep, DenoiseStep, ClaheStep>;

// Applies the steps in order to an 8-bit BGR or grayscale image; an empty chain returns
// its input. Throws std::invalid_argument for a step outside its valid range.
class PreprocessingChain {
 public:
  PreprocessingChain() = default;
  explicit PreprocessingChain(std::vector<PreprocessingStep> steps);
  [[nodiscard]] cv::Mat apply(const cv::Mat& image) const;
  [[nodiscard]] bool empty() const { return steps_.empty(); }

 private:
  std::vector<PreprocessingStep> steps_;
};

}  // namespace vaultgate::vision
