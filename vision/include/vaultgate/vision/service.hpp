#pragma once

// The VisionService gRPC contract (proto/vaultgate/v1/vision_service.proto) served by the C++
// pipeline, ported from py/src/vaultgate/vision_service/server.py and
// py/src/vaultgate/pipeline/evidence_source.py.
//
// The server listens on a literal loopback address only, in plaintext, which is acceptable
// only because it never leaves the machine (docs/threat-model.md, T5). Every failure becomes a
// gRPC status the client turns into a denial: malformed requests INVALID_ARGUMENT, camera or
// model problems UNAVAILABLE, anything else INTERNAL without details.

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "vaultgate/v1/evidence.pb.h"
#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/challenge.hpp"
#include "vaultgate/vision/face_pipeline.hpp"

namespace vaultgate::vision {

// What GetInfo reports about the models behind a source.
struct SourceInfo {
  std::string detector_id;
  std::string model_id;
  std::string model_version;
};

// Produces evidence for one Acquire call. Throws AcquisitionError or ModelError when evidence
// is unavailable; any other exception is reported as an internal error.
class EvidenceSource {
 public:
  EvidenceSource() = default;
  EvidenceSource(const EvidenceSource&) = delete;
  EvidenceSource& operator=(const EvidenceSource&) = delete;
  EvidenceSource(EvidenceSource&&) = delete;
  EvidenceSource& operator=(EvidenceSource&&) = delete;
  virtual ~EvidenceSource() = default;

  [[nodiscard]] virtual v1::VisionEvidence acquire(const std::string& station_id) = 0;

  // Records the answer to a liveness challenge: the evidence of the last frame, with
  // `liveness_trace` set. Polls `stopped` and throws CaptureStoppedError once it is true. It
  // measures and never says whether the challenge was met. A source that cannot record answers
  // with plain evidence and no trace, so liveness is not established.
  [[nodiscard]] virtual v1::VisionEvidence record(const std::string& station_id,
                                                  const v1::LivenessChallenge& /*challenge*/,
                                                  const Stopped& /*stopped*/) {
    return acquire(station_id);
  }

  [[nodiscard]] virtual SourceInfo describe() const = 0;
};

// Acquires a frame and runs the pipeline on it. gRPC serves calls from a thread pool while
// cameras and OpenCV models are not thread-safe, so acquisitions are serialized. A challenge holds
// the camera for its whole capture.
class PipelineEvidenceSource final : public EvidenceSource {
 public:
  PipelineEvidenceSource(std::unique_ptr<FrameSource> frames, FacePipeline pipeline,
                         Clock clock = std::chrono::steady_clock::now);
  [[nodiscard]] v1::VisionEvidence acquire(const std::string& station_id) override;
  [[nodiscard]] v1::VisionEvidence record(const std::string& station_id,
                                          const v1::LivenessChallenge& challenge,
                                          const Stopped& stopped) override;
  [[nodiscard]] SourceInfo describe() const override;

 private:
  std::unique_ptr<FrameSource> frames_;
  FacePipeline pipeline_;
  Clock clock_;
  std::timed_mutex lock_;
};

// Whether a capture that was stopped at `now` was stopped by its deadline, and not by a caller
// that cancelled. gRPC keeps its own clock and may end a call slightly before the wall clock
// reaches the deadline, so a stop just before it counts too.
[[nodiscard]] bool stopped_by_deadline(std::chrono::system_clock::time_point now,
                                       std::chrono::system_clock::time_point deadline);

// A host that is not a literal loopback IP address (no names, no wildcard).
class LoopbackRequiredError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// The server could not listen (port taken, address unusable).
class ServiceStartError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// A started VisionService. Destroying it shuts the server down.
class VisionServer {
 public:
  // Listens on host:port (port 0 picks a free one) with SO_REUSEPORT off.
  [[nodiscard]] static std::unique_ptr<VisionServer> start(EvidenceSource& source,
                                                           const std::string& host,
                                                           std::uint16_t port);
  VisionServer(const VisionServer&) = delete;
  VisionServer& operator=(const VisionServer&) = delete;
  VisionServer(VisionServer&&) = delete;
  VisionServer& operator=(VisionServer&&) = delete;
  ~VisionServer();

  // "127.0.0.1:50051" or "[::1]:50051", with the bound port.
  [[nodiscard]] std::string address() const;
  [[nodiscard]] std::uint16_t port() const;
  void wait();
  void shutdown();

 private:
  struct State;
  explicit VisionServer(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

}  // namespace vaultgate::vision
