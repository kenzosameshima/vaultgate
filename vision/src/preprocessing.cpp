// Photometric steps of phase 2; see preprocessing.py.

#include "vaultgate/vision/preprocessing.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/cvstd_wrapper.hpp>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/saturate.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

namespace vaultgate::vision {
namespace {

constexpr int kLevels = 256;
constexpr double kMaxLevel = 255.0;
constexpr int kBilateralDiameter = 5;
constexpr double kBilateralSigmaPerStrength = 10.0;

void check(const GammaStep& step) {
  if (!(step.gamma > 0) || !std::isfinite(step.gamma)) {
    throw std::invalid_argument("gamma must be positive");
  }
}

void check(const DenoiseStep& step) {
  if (!(step.strength > 0) || !std::isfinite(step.strength)) {
    throw std::invalid_argument("denoising strength must be positive");
  }
}

void check(const ClaheStep& step) {
  if (!(step.clip_limit > 0) || !std::isfinite(step.clip_limit) || step.tile_grid < 1) {
    throw std::invalid_argument("CLAHE needs a positive clip limit and tile grid");
  }
}

cv::Mat apply_step(const GammaStep& step, const cv::Mat& image) {
  // Same table as numpy: round(255 * (i / 255) ** (1 / gamma)), clipped to [0, 255].
  // nearbyint rounds half to even in the default rounding mode, as np.round does.
  cv::Mat table(1, kLevels, CV_8U);
  for (int i = 0; i < kLevels; ++i) {
    const double value = std::nearbyint(kMaxLevel * std::pow(i / kMaxLevel, 1.0 / step.gamma));
    table.at<uchar>(i) = cv::saturate_cast<uchar>(value);
  }
  cv::Mat out;
  cv::LUT(image, table, out);
  return out;
}

cv::Mat apply_step(const DenoiseStep& step, const cv::Mat& image) {
  cv::Mat out;
  if (step.method == DenoiseStep::Method::kBilateral) {
    const double sigma = step.strength * kBilateralSigmaPerStrength;
    cv::bilateralFilter(image, out, kBilateralDiameter, sigma, sigma);
  } else if (image.channels() == 3) {
    const auto h = static_cast<float>(step.strength);
    cv::fastNlMeansDenoisingColored(image, out, h, h);
  } else {
    cv::fastNlMeansDenoising(image, out, static_cast<float>(step.strength));
  }
  return out;
}

cv::Mat apply_step(const ClaheStep& step, const cv::Mat& image) {
  const cv::Ptr<cv::CLAHE> clahe =
      cv::createCLAHE(step.clip_limit, cv::Size(step.tile_grid, step.tile_grid));
  cv::Mat out;
  if (image.channels() == 1) {
    clahe->apply(image, out);
    return out;
  }
  cv::Mat lab;
  cv::cvtColor(image, lab, cv::COLOR_BGR2Lab);
  std::vector<cv::Mat> channels;
  cv::split(lab, channels);
  clahe->apply(channels[0], channels[0]);
  cv::merge(channels, lab);
  cv::cvtColor(lab, out, cv::COLOR_Lab2BGR);
  return out;
}

}  // namespace

PreprocessingChain::PreprocessingChain(std::vector<PreprocessingStep> steps)
    : steps_(std::move(steps)) {
  for (const auto& step : steps_) {
    std::visit([](const auto& s) { check(s); }, step);
  }
}

cv::Mat PreprocessingChain::apply(const cv::Mat& image) const {
  cv::Mat current = image.clone();
  for (const auto& step : steps_) {
    current = std::visit([&current](const auto& s) { return apply_step(s, current); }, step);
  }
  return current;
}

}  // namespace vaultgate::vision
