// Pipeline measurements as contract messages; see to_evidence() in pipeline.py.

#include "vaultgate/vision/evidence.hpp"

#include <chrono>
#include <cstdint>

#include <google/protobuf/timestamp.pb.h>

#include "vaultgate/v1/evidence.pb.h"
#include "vaultgate/vision/face_pipeline.hpp"
#include "vaultgate/vision/pipeline.hpp"

namespace vaultgate::vision {
namespace {

constexpr std::int64_t kNanosPerSecond = 1'000'000'000;

v1::LivenessMethod contract_value(LivenessMethod method) {
  switch (method) {
    case LivenessMethod::kBlink:
      return v1::LIVENESS_METHOD_BLINK;
    case LivenessMethod::kActiveChallenge:
      return v1::LIVENESS_METHOD_ACTIVE_CHALLENGE;
    case LivenessMethod::kNone:
      break;
  }
  return v1::LIVENESS_METHOD_NONE;
}

}  // namespace

google::protobuf::Timestamp to_timestamp(std::chrono::system_clock::time_point at) {
  const auto nanos =
      std::chrono::duration_cast<std::chrono::nanoseconds>(at.time_since_epoch()).count();
  auto seconds = nanos / kNanosPerSecond;
  auto rest = nanos % kNanosPerSecond;
  if (rest < 0) {  // before 1970: nanos must stay in [0, 1e9)
    rest += kNanosPerSecond;
    --seconds;
  }
  google::protobuf::Timestamp stamp;
  stamp.set_seconds(seconds);
  stamp.set_nanos(static_cast<std::int32_t>(rest));
  return stamp;
}

v1::BoundingBox to_bounding_box(const Box& box) {
  v1::BoundingBox message;
  message.set_x(static_cast<float>(box.x));
  message.set_y(static_cast<float>(box.y));
  message.set_width(static_cast<float>(box.width));
  message.set_height(static_cast<float>(box.height));
  return message;
}

v1::VisionEvidence to_evidence(const FaceAnalysis& analysis) {
  v1::VisionEvidence evidence;
  evidence.set_frame_id(analysis.frame_id);
  *evidence.mutable_captured_at() = to_timestamp(analysis.captured_at);
  evidence.set_face_count(static_cast<std::uint32_t>(face_count(analysis)));
  evidence.set_model_id(analysis.model_id);
  evidence.set_model_version(analysis.model_version);
  evidence.set_detector_id(analysis.detector_id);
  evidence.set_liveness_method(contract_value(analysis.liveness.method));
  evidence.set_liveness_score(static_cast<float>(analysis.liveness.score));
  if (face_count(analysis) == 1 && analysis.embedding && analysis.quality) {
    *evidence.mutable_bbox() = to_bounding_box(analysis.detections.front().box);
    evidence.mutable_embedding()->Add(analysis.embedding->begin(), analysis.embedding->end());
    const Quality& q = *analysis.quality;
    v1::QualityMetrics& quality = *evidence.mutable_quality();
    quality.set_sharpness(static_cast<float>(q.sharpness));
    quality.set_brightness(static_cast<float>(q.brightness));
    quality.set_contrast(static_cast<float>(q.contrast));
    quality.set_face_size_px(static_cast<float>(q.face_size_px));
    quality.set_yaw_deg(static_cast<float>(q.yaw_deg));
    quality.set_pitch_deg(static_cast<float>(q.pitch_deg));
    quality.set_roll_deg(static_cast<float>(q.roll_deg));
  }
  return evidence;
}

}  // namespace vaultgate::vision
