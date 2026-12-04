// The orchestrator of the five phases; see pipeline.py.

#include "vaultgate/vision/face_pipeline.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/pipeline.hpp"

namespace vaultgate::vision {

LivenessResult NoLivenessCheck::check(const Frame& /*frame*/, const Detection& /*face*/) {
  return {.method = LivenessMethod::kNone, .score = 0.0};
}

FacePipeline::FacePipeline(FacePipelineParts parts) : parts_(std::move(parts)) {
  if (!parts_.detector || !parts_.embedder) {
    throw std::invalid_argument("a face pipeline needs a detector and an embedder");
  }
  if (!parts_.liveness) {
    parts_.liveness = std::make_unique<NoLivenessCheck>();
  }
}

FaceAnalysis FacePipeline::analyze(const Frame& frame) const {
  const cv::Mat prepared = parts_.frame_steps.apply(frame.image);  // phase 2 (photometric)
  FaceAnalysis analysis{.frame_id = frame.frame_id,
                        .captured_at = frame.captured_at,
                        .detections = parts_.detector->detect(prepared),  // phase 3
                        .embedding = std::nullopt,
                        .quality = std::nullopt,
                        .liveness = {},
                        .detector_id = detector_id(),
                        .model_id = model_id(),
                        .model_version = model_version()};
  if (analysis.detections.size() == 1) {
    const Detection& face = analysis.detections.front();
    FaceCrop crop = parts_.aligner.align(prepared, face);  // phase 2 (geometric)
    crop.image = parts_.face_steps.apply(crop.image);
    analysis.embedding = parts_.embedder->embed(crop);      // phase 4
    analysis.quality = measure_quality(frame.image, face);  // on the raw frame
    analysis.liveness = parts_.liveness->check(frame, face);
  }
  return analysis;
}

std::string FacePipeline::detector_id() const { return parts_.detector->detector_id(); }
std::string FacePipeline::model_id() const { return parts_.embedder->model_id(); }
std::string FacePipeline::model_version() const { return parts_.embedder->model_version(); }

}  // namespace vaultgate::vision
