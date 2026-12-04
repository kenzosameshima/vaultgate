#pragma once

// The VisionService gRPC contract (proto/vaultgate/v1/vision_service.proto) served by the C++
// pipeline, ported from py/src/vaultgate/vision_service/server.py and
// py/src/vaultgate/pipeline/evidence_source.py.
//
// The server listens on a literal loopback address only, in plaintext, which is acceptable
// only because it never leaves the machine (docs/threat-model.md, T5). Every failure becomes a
// gRPC status the client turns into a denial: malformed requests INVALID_ARGUMENT, camera or
// model problems UNAVAILABLE, anything else INTERNAL without details.

#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "vaultgate/v1/evidence.pb.h"
#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/face_pipeline.hpp"

namespace vaultgate::vision {

// Encodes an analysis as the contract's VisionEvidence; nonce and station are left unset.
// Box, embedding and quality are set only for exactly one face, as in to_evidence() (Python).
[[nodiscard]] v1::VisionEvidence to_evidence(const FaceAnalysis& analysis);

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
  [[nodiscard]] virtual SourceInfo describe() const = 0;
};

// Acquires a frame and runs the pipeline on it. gRPC serves calls from a thread pool while
// cameras and OpenCV models are not thread-safe, so acquisitions are serialized.
class PipelineEvidenceSource final : public EvidenceSource {
 public:
  PipelineEvidenceSource(std::unique_ptr<FrameSource> frames, FacePipeline pipeline);
  [[nodiscard]] v1::VisionEvidence acquire(const std::string& station_id) override;
  [[nodiscard]] SourceInfo describe() const override;

 private:
  std::unique_ptr<FrameSource> frames_;
  FacePipeline pipeline_;
  std::mutex lock_;
};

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
