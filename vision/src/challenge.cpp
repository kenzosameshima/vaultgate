// Sequence capture for a liveness challenge; see challenge.py.
//
// Embedding is the slow phase, so it runs after the last frame: during the capture it would
// open gaps between frames.

#include "vaultgate/vision/challenge.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

#include <opencv2/core/types.hpp>

#include "vaultgate/v1/evidence.pb.h"
#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/evidence.hpp"
#include "vaultgate/vision/face_pipeline.hpp"
#include "vaultgate/vision/pipeline.hpp"

namespace vaultgate::vision {
namespace {

// Shifts are changes of parallax since the first frame. The values, and why they were chosen,
// are those of challenge.py; the two must change together.
constexpr double kFrontalShift = 0.10;
constexpr double kKeyShift = 0.12;
constexpr double kTurnShift = 0.18;
constexpr double kSettledShift = 0.05;
constexpr int kSettledFrames = 3;
constexpr std::size_t kMaxPeaks = 10;

struct Sample {
  std::uint32_t offset_ms = 0;
  int index = 0;  // in the trace
  DetectedFrame detected;
};

// The head away from frontal, to one side.
struct Excursion {
  bool to_left = false;
  double peak_shift = 0;
  Sample peak;
};

// Finds the furthest frame of every turn and tells when the subject seems done.
class TurnWatcher {
 public:
  explicit TurnWatcher(int turns_asked) : turns_asked_(turns_asked) {}

  [[nodiscard]] bool done() const { return turns_ >= turns_asked_ && settled_ >= kSettledFrames; }
  [[nodiscard]] const std::vector<Excursion>& furthest() const { return furthest_; }

  void watch(const Sample& sample) {
    const Detection* face = single_face(sample.detected);
    const std::optional<double> parallax =
        face != nullptr && face->landmarks ? nose_parallax(*face->landmarks) : std::nullopt;
    if (!parallax) {
      settled_ = 0;
      return;
    }
    if (!reference_) {
      reference_ = parallax;
    }
    const double shift = *parallax - *reference_;
    const double distance = std::abs(shift);
    settled_ = distance <= kSettledShift ? settled_ + 1 : 0;
    if (distance <= kFrontalShift) {
      close();
      return;
    }
    const bool to_left = shift > 0;
    if (current_ && current_->to_left != to_left) {
      close();
    }
    if (!current_ || distance > current_->peak_shift) {
      current_ = Excursion{.to_left = to_left, .peak_shift = distance, .peak = sample};
    }
  }

  // Ends the current excursion, if any.
  void close() {
    if (current_ && current_->peak_shift >= kKeyShift) {
      if (current_->peak_shift >= kTurnShift) {
        ++turns_;
      }
      furthest_.push_back(std::move(*current_));
      if (furthest_.size() > kMaxPeaks) {
        // Of those just as far the latest goes.
        const auto nearest =
            std::ranges::min_element(furthest_ | std::views::reverse, {}, &Excursion::peak_shift);
        furthest_.erase(std::next(nearest).base());
      }
    }
    current_.reset();
  }

 private:
  int turns_asked_;
  int turns_ = 0;
  int settled_ = 0;
  std::optional<double> reference_;
  std::optional<Excursion> current_;
  std::vector<Excursion> furthest_;
};

void go_on(const Stopped& stopped) {
  if (stopped()) {
    throw CaptureStoppedError("the caller no longer waits for the capture");
  }
}

void set_point(v1::Point& out, const cv::Point2f& point) {
  out.set_x(point.x);
  out.set_y(point.y);
}

v1::LivenessFrame measured(const Sample& sample) {
  v1::LivenessFrame message;
  message.set_offset_ms(sample.offset_ms);
  message.set_face_count(static_cast<std::uint32_t>(sample.detected.detections.size()));
  const Detection* face = single_face(sample.detected);
  if (face == nullptr) {
    return message;
  }
  *message.mutable_bbox() = to_bounding_box(face->box);
  if (face->landmarks) {
    const auto& [right_eye, left_eye, nose, right_mouth, left_mouth] = *face->landmarks;
    v1::FaceLandmarks& landmarks = *message.mutable_landmarks();
    set_point(*landmarks.mutable_right_eye(), right_eye);
    set_point(*landmarks.mutable_left_eye(), left_eye);
    set_point(*landmarks.mutable_nose(), nose);
    set_point(*landmarks.mutable_right_mouth(), right_mouth);
    set_point(*landmarks.mutable_left_mouth(), left_mouth);
  }
  return message;
}

}  // namespace

std::optional<double> nose_parallax(const Landmarks& landmarks) {
  const auto cross = [](const cv::Point2d& a, const cv::Point2d& b) {
    return (a.x * b.y) - (a.y * b.x);
  };
  const cv::Point2d right_eye = landmarks[0];
  const cv::Point2d left_eye = landmarks[1];
  const cv::Point2d nose = landmarks[2];
  const cv::Point2d right_mouth = landmarks[3];
  const cv::Point2d left_mouth = landmarks[4];
  const cv::Point2d eye_mid = (right_eye + left_eye) / 2;
  const cv::Point2d mouth = ((right_mouth + left_mouth) / 2) - eye_mid;
  const double area = cross(left_eye - right_eye, mouth);
  if (area == 0 || !std::isfinite(area)) {
    return std::nullopt;
  }
  const double parallax = cross(nose - eye_mid, mouth) / area;
  return std::isfinite(parallax) ? std::optional(parallax) : std::nullopt;
}

v1::VisionEvidence record_challenge(FrameSource& frames, const FacePipeline& pipeline,
                                    const v1::LivenessChallenge& challenge, const Stopped& stopped,
                                    const Clock& clock) {
  using std::chrono::milliseconds;
  go_on(stopped);
  // A frame from before the request does not show the answer to it.
  frames.discard_buffered();
  TurnWatcher watcher(challenge.turns_size());
  v1::LivenessTrace trace;
  *trace.mutable_challenge() = challenge;
  std::optional<Sample> first;
  std::optional<Sample> last;
  std::chrono::steady_clock::time_point started;
  while (!watcher.done()) {
    go_on(stopped);
    const Frame frame = frames.read();
    const auto now = clock();
    if (!first) {
      started = now;
    }
    // Rounded half up, as in Python; the clock never goes back.
    const auto offset =
        std::chrono::duration_cast<milliseconds>(now - started + std::chrono::microseconds(500))
            .count();
    if (std::cmp_greater(offset, challenge.max_duration_ms())) {
      break;
    }
    if (last && std::cmp_less_equal(offset, last->offset_ms)) {
      continue;  // offsets must increase; too soon to be told apart from the last frame
    }
    last = Sample{.offset_ms = static_cast<std::uint32_t>(offset),
                  .index = trace.frames_size(),
                  .detected = pipeline.detect(frame)};
    if (!first) {
      first = last;
    }
    *trace.add_frames() = measured(*last);
    watcher.watch(*last);
  }
  watcher.close();
  if (!first || !last) {  // the first offset is 0, so there is always one
    throw std::logic_error("a capture has at least one frame");
  }

  go_on(stopped);
  *trace.mutable_started_at() = to_timestamp(first->detected.frame.captured_at);
  v1::VisionEvidence evidence = to_evidence(pipeline.measure(last->detected));
  // Whatever checker the pipeline has, a challenge is only measured here.
  evidence.set_liveness_method(v1::LIVENESS_METHOD_NONE);
  evidence.set_liveness_score(0);
  *trace.mutable_frames(last->index)->mutable_embedding() = evidence.embedding();

  const auto embed = [&](const Sample& sample) {
    if (sample.index == last->index) {
      return;  // already embedded, as the evidence
    }
    go_on(stopped);
    if (const auto embedding = pipeline.embed(sample.detected)) {
      trace.mutable_frames(sample.index)
          ->mutable_embedding()
          ->Add(embedding->begin(), embedding->end());
    }
  };
  embed(*first);
  for (const Excursion& excursion : watcher.furthest()) {
    embed(excursion.peak);
  }
  *evidence.mutable_liveness_trace() = std::move(trace);
  return evidence;
}

}  // namespace vaultgate::vision
