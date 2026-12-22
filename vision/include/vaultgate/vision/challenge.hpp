#pragma once

// Records the sequence that answers a head-turn challenge (ADR 0013), ported from
// py/src/vaultgate/pipeline/challenge.py.
//
// This side only measures: the face count, box and landmarks of every frame, and the
// embeddings of a few key frames. Whether the challenge was met is the core's decision, and
// nothing here claims it. The parallax of the nose serves two purposes only: to choose which
// frames to embed, and to stop once the subject seems done. A wrong guess costs a denial,
// never a grant.
//
// proto/testdata/liveness_capture.json holds captures both implementations must record alike.

#include <chrono>
#include <functional>
#include <optional>
#include <stdexcept>

#include "vaultgate/v1/evidence.pb.h"
#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/face_pipeline.hpp"
#include "vaultgate/vision/pipeline.hpp"

namespace vaultgate::vision {

// The caller cancelled the capture or its deadline passed; there is no evidence.
class CaptureStoppedError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

using Clock = std::function<std::chrono::steady_clock::time_point()>;
using Stopped = std::function<bool()>;

// Position of the nose along the eye line, in eye distances, positive towards the subject's
// own left eye; nothing for degenerate landmarks.
[[nodiscard]] std::optional<double> nose_parallax(const Landmarks& landmarks);

// Captures the answer to `challenge`: the evidence of the last frame, with the trace. Throws
// CaptureStoppedError as soon as `stopped` is seen to be true, and whatever the camera or a
// model throws.
[[nodiscard]] v1::VisionEvidence record_challenge(FrameSource& frames, const FacePipeline& pipeline,
                                                  const v1::LivenessChallenge& challenge,
                                                  const Stopped& stopped, const Clock& clock);

}  // namespace vaultgate::vision
