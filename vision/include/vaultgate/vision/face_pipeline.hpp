#pragma once

// The orchestrator, ported from py/src/vaultgate/pipeline/pipeline.py: runs the five phases
// on one frame and records what it measured.
//
//   frame -> frame preprocessing -> detection -> (exactly one face?) -> alignment
//         -> face preprocessing -> embedding  +  quality, liveness -> FaceAnalysis
//
// Only a frame with exactly one face yields an embedding. Zero or several faces produce an
// analysis with the detections and no embedding, which the policy denies. Errors inside a
// phase are not caught here: they propagate, and the caller turns them into a denial.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/pipeline.hpp"
#include "vaultgate/vision/preprocessing.hpp"

namespace vaultgate::vision {

// Phase 3: finds faces in a preprocessed frame.
class Detector {
 public:
  Detector() = default;
  Detector(const Detector&) = delete;
  Detector& operator=(const Detector&) = delete;
  Detector(Detector&&) = delete;
  Detector& operator=(Detector&&) = delete;
  virtual ~Detector() = default;

  [[nodiscard]] virtual std::vector<Detection> detect(const cv::Mat& frame) = 0;
  [[nodiscard]] virtual std::string detector_id() const = 0;
  // Whether detections carry landmarks, which a liveness challenge needs.
  [[nodiscard]] virtual bool reports_landmarks() const = 0;
};

// Phase 4: turns an aligned face crop into a feature vector.
class Embedder {
 public:
  Embedder() = default;
  Embedder(const Embedder&) = delete;
  Embedder& operator=(const Embedder&) = delete;
  Embedder(Embedder&&) = delete;
  Embedder& operator=(Embedder&&) = delete;
  virtual ~Embedder() = default;

  [[nodiscard]] virtual std::vector<float> embed(const FaceCrop& face) = 0;
  [[nodiscard]] virtual std::string model_id() const = 0;
  [[nodiscard]] virtual std::string model_version() const = 0;
};

// How a liveness score was obtained; mirrors LivenessMethod in evidence.proto.
enum class LivenessMethod : std::uint8_t { kNone, kBlink, kActiveChallenge };

struct LivenessResult {
  LivenessMethod method = LivenessMethod::kNone;
  double score = 0;  // in [0, 1]; meaningless when the method is kNone
};

// Evidence that the face belongs to a live person, not a photo or a screen.
class LivenessChecker {
 public:
  LivenessChecker() = default;
  LivenessChecker(const LivenessChecker&) = delete;
  LivenessChecker& operator=(const LivenessChecker&) = delete;
  LivenessChecker(LivenessChecker&&) = delete;
  LivenessChecker& operator=(LivenessChecker&&) = delete;
  virtual ~LivenessChecker() = default;

  [[nodiscard]] virtual LivenessResult check(const Frame& frame, const Detection& face) = 0;
};

// The stub until Phase 4: never claims liveness, so levels that require it deny.
class NoLivenessCheck final : public LivenessChecker {
 public:
  [[nodiscard]] LivenessResult check(const Frame& frame, const Detection& face) override;
};

// A frame after phases 2 (photometric) and 3: what a face can still be measured on.
struct DetectedFrame {
  Frame frame;
  cv::Mat prepared;
  std::vector<Detection> detections;
};

// The face, or null unless there is exactly one. It points into `detected`.
[[nodiscard]] inline const Detection* single_face(const DetectedFrame& detected) {
  return detected.detections.size() == 1 ? &detected.detections.front() : nullptr;
}

// Everything the pipeline measured on one frame.
struct FaceAnalysis {
  std::string frame_id;
  std::chrono::system_clock::time_point captured_at;
  std::vector<Detection> detections;
  std::optional<std::vector<float>> embedding;  // only with exactly one face
  std::optional<Quality> quality;               // only with exactly one face
  LivenessResult liveness;
  std::string detector_id;
  std::string model_id;
  std::string model_version;
};

[[nodiscard]] inline std::size_t face_count(const FaceAnalysis& analysis) {
  return analysis.detections.size();
}

struct FacePipelineParts {
  std::unique_ptr<Detector> detector;  // required
  std::unique_ptr<Embedder> embedder;  // required
  FaceAligner aligner;
  PreprocessingChain frame_steps;
  PreprocessingChain face_steps;
  std::unique_ptr<LivenessChecker> liveness;  // NoLivenessCheck when empty
};

class FacePipeline {
 public:
  // Throws std::invalid_argument without a detector or an embedder.
  explicit FacePipeline(FacePipelineParts parts);

  [[nodiscard]] FaceAnalysis analyze(const Frame& frame) const;

  // The two halves of analyze(), for captures that do not embed every frame: detect() runs
  // phases 2 (photometric) and 3, and measure() the rest.
  [[nodiscard]] DetectedFrame detect(const Frame& frame) const;
  [[nodiscard]] FaceAnalysis measure(const DetectedFrame& detected) const;

  // The embedding of the frame's face; nothing unless there is exactly one.
  [[nodiscard]] std::optional<std::vector<float>> embed(const DetectedFrame& detected) const;

  // The embedding of the largest face whose box contains the image centre, or nothing; for
  // evaluation datasets only. Datasets such as LFW are cropped around one subject but often
  // show other people behind them, which analyze() would refuse.
  [[nodiscard]] std::optional<std::pair<std::vector<float>, Detection>> embed_subject(
      const cv::Mat& image) const;

  [[nodiscard]] std::string detector_id() const;
  [[nodiscard]] bool reports_landmarks() const;
  [[nodiscard]] std::string model_id() const;
  [[nodiscard]] std::string model_version() const;

 private:
  FacePipelineParts parts_;
};

}  // namespace vaultgate::vision
