// Quality metrics, head pose and alignment; see quality.py and preprocessing.py.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/core/base.hpp>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/imgproc.hpp>

#include "vaultgate/vision/pipeline.hpp"

namespace vaultgate::vision {
namespace {

constexpr int kTemplateSize = 112;

// Five-point template for a 112x112 face, the one SFace was trained with.
constexpr std::array<std::array<float, 2>, 5> kTemplate{{
    {38.2946F, 51.6963F},
    {73.5318F, 51.5014F},
    {56.0252F, 71.7366F},
    {41.5493F, 92.3655F},
    {70.7299F, 92.2041F},
}};

double degrees(double radians) { return radians * 180.0 / std::numbers::pi; }

// Nose height between the eye line and the mouth line on a frontal face,
// computed in single precision like the reference.
double frontal_nose_ratio() {
  const float eyes = (kTemplate[0][1] + kTemplate[1][1]) / 2.0F;
  const float mouth = (kTemplate[3][1] + kTemplate[4][1]) / 2.0F;
  return static_cast<double>((kTemplate[2][1] - eyes) / (mouth - eyes));
}

cv::Mat to_gray(const cv::Mat& frame) {
  if (frame.channels() == 1) {
    return frame;
  }
  cv::Mat gray;
  cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
  return gray;
}

}  // namespace

std::array<double, 3> estimate_pose(const Landmarks& landmarks) {
  std::array<cv::Point2d, 5> points{};
  std::ranges::transform(landmarks, points.begin(),
                         [](const cv::Point2f& p) { return cv::Point2d(p.x, p.y); });
  const cv::Point2d eye_vector = points[1] - points[0];
  const double roll = std::atan2(eye_vector.y, eye_vector.x);
  // Undo the roll so yaw and pitch are measured in the face's own frame.
  const double c = std::cos(-roll);
  const double s = std::sin(-roll);
  const cv::Point2d centre = (points[0] + points[1]) * 0.5;
  std::array<cv::Point2d, 5> upright{};
  std::ranges::transform(points, upright.begin(), [&](const cv::Point2d& p) {
    const cv::Point2d d = p - centre;
    return cv::Point2d((c * d.x) - (s * d.y), (s * d.x) + (c * d.y));
  });
  const double eye_distance = std::hypot(eye_vector.x, eye_vector.y);
  const double mouth_y = (upright[3].y + upright[4].y) / 2.0;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  if (eye_distance == 0.0 || mouth_y == 0.0) {
    return {nan, nan, degrees(roll)};
  }
  const double yaw_ratio = upright[2].x / eye_distance;
  const double pitch_ratio = (upright[2].y / mouth_y) - frontal_nose_ratio();
  const double yaw = degrees(std::asin(std::clamp(2.0 * yaw_ratio, -1.0, 1.0)));
  const double pitch = degrees(std::asin(std::clamp(2.0 * pitch_ratio, -1.0, 1.0)));
  return {yaw, pitch, degrees(roll)};
}

Quality measure_quality(const cv::Mat& frame, const Detection& detection) {
  const Box& box = detection.box;
  const int x0 = std::max(0, static_cast<int>(box.x));
  const int y0 = std::max(0, static_cast<int>(box.y));
  const int x1 = std::min(frame.cols, static_cast<int>(box.x + box.width));
  const int y1 = std::min(frame.rows, static_cast<int>(box.y + box.height));
  const double nan = std::numeric_limits<double>::quiet_NaN();
  Quality quality{.sharpness = nan,
                  .brightness = nan,
                  .contrast = nan,
                  .face_size_px = std::min(box.width, box.height),
                  .yaw_deg = nan,
                  .pitch_deg = nan,
                  .roll_deg = nan};
  if (x1 > x0 && y1 > y0) {
    // A copy, so the Laplacian reflects at the box border instead of reading the
    // pixels around it, like the reference (which filters a standalone array).
    const cv::Mat region = to_gray(frame)(cv::Rect(x0, y0, x1 - x0, y1 - y0)).clone();
    cv::Mat laplacian;
    cv::Laplacian(region, laplacian, CV_64F);
    cv::Scalar mean;
    cv::Scalar deviation;
    cv::meanStdDev(laplacian, mean, deviation);
    quality.sharpness = deviation[0] * deviation[0];
    cv::meanStdDev(region, mean, deviation);
    quality.brightness = mean[0];
    quality.contrast = deviation[0];
  }
  if (detection.landmarks) {
    const auto [yaw, pitch, roll] = estimate_pose(*detection.landmarks);
    quality.yaw_deg = yaw;
    quality.pitch_deg = pitch;
    quality.roll_deg = roll;
  }
  return quality;
}

std::optional<cv::Mat> similarity_transform(const Landmarks& landmarks, int size) {
  const float scale = static_cast<float>(size) / static_cast<float>(kTemplateSize);
  const std::vector<cv::Point2f> source(landmarks.begin(), landmarks.end());
  std::vector<cv::Point2f> target;
  target.reserve(kTemplate.size());
  for (const auto& [x, y] : kTemplate) {
    target.emplace_back(x * scale, y * scale);
  }
  cv::Mat transform = cv::estimateAffinePartial2D(source, target, cv::noArray(), cv::LMEDS);
  if (transform.empty() || !cv::checkRange(transform)) {
    return std::nullopt;
  }
  return transform;
}

FaceAligner::FaceAligner(const AlignmentOptions& options)
    : size_(options.output_size), margin_(options.margin) {}

FaceCrop FaceAligner::align(const cv::Mat& frame, const Detection& detection) const {
  if (detection.landmarks) {
    if (const auto transform = similarity_transform(*detection.landmarks, size_)) {
      cv::Mat warped;
      cv::warpAffine(frame, warped, *transform, cv::Size(size_, size_), cv::INTER_LINEAR,
                     cv::BORDER_REPLICATE);
      return {.image = warped, .aligned = true};
    }
  }
  // No usable landmarks: square crop around the box, clipped to the frame.
  // std::nearbyint rounds half to even, like Python's round().
  const Box& box = detection.box;
  const double side = std::max(box.width, box.height) * (1 + (2 * margin_));
  const double cx = box.x + (box.width / 2);
  const double cy = box.y + (box.height / 2);
  const auto clip = [](double v, int lo, int hi) {
    return std::clamp(static_cast<int>(std::nearbyint(v)), lo, hi);
  };
  const int x0 = clip(cx - (side / 2), 0, frame.cols - 1);
  const int y0 = clip(cy - (side / 2), 0, frame.rows - 1);
  const int x1 = clip(cx + (side / 2), x0 + 1, frame.cols);
  const int y1 = clip(cy + (side / 2), y0 + 1, frame.rows);
  cv::Mat resized;
  cv::resize(frame(cv::Rect(x0, y0, x1 - x0, y1 - y0)), resized, cv::Size(size_, size_), 0, 0,
             cv::INTER_AREA);
  return {.image = resized, .aligned = false};
}

}  // namespace vaultgate::vision
