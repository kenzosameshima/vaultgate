#pragma once

// The reference pipeline's phases 2 to 4 in C++, ported from py/src/vaultgate/pipeline:
// quality metrics and head pose (quality.py), landmark alignment (preprocessing.py),
// YuNet detection (segmentation.py) and SFace embeddings (features.py).
//
// Every function either returns a result or throws; nothing guesses. Model files
// are verified against their pinned SHA-256 before they are loaded.

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/objdetect/face.hpp>

namespace vaultgate::vision {

// Axis-aligned box in pixel coordinates of the frame.
struct Box {
  double x = 0;
  double y = 0;
  double width = 0;
  double height = 0;
};

// Five landmarks in the subject's order: right eye, left eye, nose tip, right and
// left mouth corner (the subject's right eye appears on the left of the image).
using Landmarks = std::array<cv::Point2f, 5>;

// One face found by a detector.
struct Detection {
  Box box;
  double score = 0;
  std::optional<Landmarks> landmarks;
};

// Quality of a face region; pose angles are NaN without landmarks.
struct Quality {
  double sharpness = 0;     // variance of the Laplacian of the face region
  double brightness = 0;    // mean luma in [0, 255]
  double contrast = 0;      // standard deviation of the luma
  double face_size_px = 0;  // shorter side of the box
  double yaw_deg = 0;
  double pitch_deg = 0;
  double roll_deg = 0;
};

// Measured on the raw BGR frame, before any photometric correction.
[[nodiscard]] Quality measure_quality(const cv::Mat& frame, const Detection& detection);

// Head pose (yaw, pitch, roll) in degrees from the five landmarks; a coarse
// geometric estimate meant only to reject strongly turned faces.
[[nodiscard]] std::array<double, 3> estimate_pose(const Landmarks& landmarks);

// The similarity transform that maps the landmarks onto the template for a
// square crop of `size` pixels, or nothing for degenerate landmarks.
[[nodiscard]] std::optional<cv::Mat> similarity_transform(const Landmarks& landmarks, int size);

// A square face crop and whether it was aligned on landmarks.
struct FaceCrop {
  cv::Mat image;
  bool aligned = false;
};

// Alignment settings of config/pipeline.yaml.
struct AlignmentOptions {
  int output_size = 112;  // side of the square crop
  double margin = 0.2;    // context around the box when there are no landmarks
};

// Aligns on landmarks when they are usable; otherwise crops the box expanded by
// `margin`, made square and clipped to the frame.
class FaceAligner {
 public:
  explicit FaceAligner(const AlignmentOptions& options = {});
  [[nodiscard]] FaceCrop align(const cv::Mat& frame, const Detection& detection) const;

 private:
  int size_;
  double margin_;
};

// Raised when a model file is missing or fails its integrity check, or when the configured
// model cannot do what a request needs.
class ModelError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Checks size and SHA-256 (lowercase hex) of a model file; throws ModelError.
void verify_model(const std::filesystem::path& path, const std::string& sha256,
                  std::uintmax_t size);

// Lowercase hex SHA-256 of a file.
[[nodiscard]] std::string sha256_of(const std::filesystem::path& path);

// A pinned model file: where it is and what it must hash to.
struct ModelFile {
  std::filesystem::path path;
  std::string sha256;
  std::uintmax_t size = 0;
};

// Detection settings of config/pipeline.yaml.
struct YuNetOptions {
  float score_threshold = 0.8F;
  float nms_threshold = 0.3F;
  int top_k = 50;
};

// YuNet face detector (OpenCV Zoo) through OpenCV's DNN module.
class YuNetDetector {
 public:
  explicit YuNetDetector(const ModelFile& model, const YuNetOptions& options = {});
  [[nodiscard]] std::vector<Detection> detect(const cv::Mat& frame);

 private:
  cv::Ptr<cv::FaceDetectorYN> net_;
};

// SFace embeddings (OpenCV Zoo) of a 112x112 aligned BGR face; compared with cosine.
class SFaceEmbedder {
 public:
  explicit SFaceEmbedder(const ModelFile& model);
  [[nodiscard]] std::vector<float> embed(const FaceCrop& face);

 private:
  cv::Ptr<cv::FaceRecognizerSF> net_;
};

}  // namespace vaultgate::vision
