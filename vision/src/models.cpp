// Pinned model files and the YuNet and SFace wrappers; see model_store.py,
// segmentation.py and features.py.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <system_error>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/face.hpp>
#include <picosha2.h>

#include "vaultgate/vision/pipeline.hpp"

namespace vaultgate::vision {
namespace {

constexpr int kSFaceInput = 112;
constexpr int kYuNetScoreColumn = 14;
constexpr int kLandmarkCount = 5;

}  // namespace

std::string sha256_of(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw ModelError("cannot read " + path.string());
  }
  std::vector<unsigned char> digest(picosha2::k_digest_size);
  picosha2::hash256(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>(),
                    digest.begin(), digest.end());
  return picosha2::bytes_to_hex_string(digest.begin(), digest.end());
}

void verify_model(const std::filesystem::path& path, const std::string& sha256,
                  std::uintmax_t size) {
  std::error_code error;
  const auto actual_size = std::filesystem::file_size(path, error);
  if (error) {
    throw ModelError("model is missing at " + path.string() +
                     "; run `uv run tasks.py fetch-models`");
  }
  if (actual_size != size || sha256_of(path) != sha256) {
    throw ModelError("model at " + path.string() + " fails its integrity check (size or SHA-256)");
  }
}

YuNetDetector::YuNetDetector(const ModelFile& model, const YuNetOptions& options) {
  verify_model(model.path, model.sha256, model.size);
  net_ = cv::FaceDetectorYN::create(model.path.string(), "", cv::Size(320, 320),
                                    options.score_threshold, options.nms_threshold, options.top_k);
}

std::vector<Detection> YuNetDetector::detect(const cv::Mat& frame) {
  net_->setInputSize(frame.size());
  cv::Mat rows;
  net_->detect(frame, rows);
  std::vector<Detection> detections;
  // Each row: box (x, y, w, h), five landmarks (x, y), score.
  for (int r = 0; r < rows.rows; ++r) {
    const auto at = [&rows, r](int column) { return rows.at<float>(r, column); };
    Landmarks points{};
    for (int i = 0; i < kLandmarkCount; ++i) {
      points.at(static_cast<std::size_t>(i)) = {at(4 + (2 * i)), at(5 + (2 * i))};
    }
    detections.push_back({.box = {.x = at(0), .y = at(1), .width = at(2), .height = at(3)},
                          .score = at(kYuNetScoreColumn),
                          .landmarks = points});
  }
  return detections;
}

SFaceEmbedder::SFaceEmbedder(const ModelFile& model) {
  verify_model(model.path, model.sha256, model.size);
  net_ = cv::FaceRecognizerSF::create(model.path.string(), "");
}

std::vector<float> SFaceEmbedder::embed(const FaceCrop& face) {
  cv::Mat image = face.image;
  if (image.channels() == 1) {
    cv::cvtColor(image, image, cv::COLOR_GRAY2BGR);
  }
  if (image.rows != kSFaceInput || image.cols != kSFaceInput) {
    cv::resize(image, image, cv::Size(kSFaceInput, kSFaceInput));
  }
  cv::Mat feature;
  net_->feature(image, feature);
  return {feature.begin<float>(), feature.end<float>()};
}

}  // namespace vaultgate::vision
