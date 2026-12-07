// The VisionService over the C++ pipeline; see server.py and evidence_source.py.

#include "vaultgate/vision/service.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include <google/protobuf/timestamp.pb.h>
#include <grpc/impl/channel_arg_names.h>
#include <grpcpp/grpcpp.h>  // IWYU pragma: keep
#include <grpcpp/security/server_credentials.h>
#include <grpcpp/support/status.h>
#include <grpcpp/support/status_code_enum.h>
#include <nlohmann/json.hpp>  // IWYU pragma: keep
#include <nlohmann/json_fwd.hpp>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif

#include "vaultgate/v1/evidence.pb.h"
#include "vaultgate/v1/vision_service.grpc.pb.h"
#include "vaultgate/v1/vision_service.pb.h"
#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/face_pipeline.hpp"
#include "vaultgate/vision/pipeline.hpp"
#include "vaultgate/vision/version.hpp"

namespace vaultgate::vision {
namespace {

constexpr std::size_t kMinNonceBytes = 16;
constexpr std::size_t kMaxNonceBytes = 64;
constexpr std::size_t kMaxStationChars = 64;
constexpr std::int64_t kNanosPerSecond = 1'000'000'000;

// One JSON line on stderr, the log format of the Python service.
void log_line(const std::string& level, const std::string& message, const std::string& station) {
  std::cerr << nlohmann::json{{"level", level},
                              {"logger", "vaultgate.vision"},
                              {"message", message},
                              {"station_id", station}}
                   .dump()
            << '\n'
            << std::flush;
}

bool station_char(char c, bool first) {
  const bool alnum = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
  return alnum || (!first && (c == '.' || c == '_' || c == '-'));
}

// The same rule as STATION_ID_RE in identifiers.py: ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$.
bool valid_station(const std::string& station) {
  if (station.empty() || station.size() > kMaxStationChars || !station_char(station[0], true)) {
    return false;
  }
  return std::all_of(station.begin() + 1, station.end(),
                     [](char c) { return station_char(c, false); });
}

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

void set_timestamp(google::protobuf::Timestamp& out, std::chrono::system_clock::time_point at) {
  const auto nanos =
      std::chrono::duration_cast<std::chrono::nanoseconds>(at.time_since_epoch()).count();
  auto seconds = nanos / kNanosPerSecond;
  auto rest = nanos % kNanosPerSecond;
  if (rest < 0) {  // before 1970: nanos must stay in [0, 1e9)
    rest += kNanosPerSecond;
    --seconds;
  }
  out.set_seconds(seconds);
  out.set_nanos(static_cast<std::int32_t>(rest));
}

class VisionServiceImpl final : public v1::VisionService::Service {
 public:
  explicit VisionServiceImpl(EvidenceSource& source) : source_(&source) {}

  grpc::Status Acquire(grpc::ServerContext* /*context*/, const v1::AcquireRequest* request,
                       v1::AcquireResponse* response) override {
    const std::size_t nonce = request->challenge_nonce().size();
    if (nonce < kMinNonceBytes || nonce > kMaxNonceBytes) {
      return {grpc::StatusCode::INVALID_ARGUMENT, "challenge_nonce must be 16 to 64 bytes"};
    }
    if (!valid_station(request->station_id())) {
      return {grpc::StatusCode::INVALID_ARGUMENT,
              "station_id must be 1-64 characters of letters, digits, '.', '_' or '-'"};
    }
    v1::VisionEvidence evidence;
    try {
      evidence = source_->acquire(request->station_id());
    } catch (const AcquisitionError& error) {
      log_line("WARNING", std::string("evidence unavailable: ") + error.what(),
               request->station_id());
      return {grpc::StatusCode::UNAVAILABLE, error.what()};
    } catch (const ModelError& error) {
      log_line("WARNING", std::string("evidence unavailable: ") + error.what(),
               request->station_id());
      return {grpc::StatusCode::UNAVAILABLE, error.what()};
    } catch (const std::exception& error) {
      // Report the failure locally, but never send internal details to the caller.
      log_line("ERROR", std::string("evidence source failed: ") + error.what(),
               request->station_id());
      return {grpc::StatusCode::INTERNAL, "internal error in the vision service"};
    } catch (...) {
      log_line("ERROR", "evidence source failed", request->station_id());
      return {grpc::StatusCode::INTERNAL, "internal error in the vision service"};
    }
    evidence.set_challenge_nonce(request->challenge_nonce());
    evidence.set_station_id(request->station_id());
    if (evidence.frame_id().empty()) {
      evidence.set_frame_id(new_frame({}, "").frame_id);
    }
    if (!evidence.has_captured_at()) {
      set_timestamp(*evidence.mutable_captured_at(), std::chrono::system_clock::now());
    }
    *response->mutable_evidence() = std::move(evidence);
    return grpc::Status::OK;
  }

  grpc::Status GetInfo(grpc::ServerContext* /*context*/, const v1::GetInfoRequest* /*request*/,
                       v1::GetInfoResponse* response) override {
    const SourceInfo info = source_->describe();
    response->set_service_version(std::string(version()));
    response->set_contract_version(v1::VisionEvidence::descriptor()->file()->package());
    response->set_detector_id(info.detector_id);
    response->set_model_id(info.model_id);
    response->set_model_version(info.model_version);
    return grpc::Status::OK;
  }

 private:
  EvidenceSource* source_;
};

// `host` as a canonical literal loopback address ("127.0.0.1", "::1"), or LoopbackRequiredError.
std::string require_loopback(const std::string& host) {
  std::array<char, INET6_ADDRSTRLEN> text{};
  in_addr v4{};
  if (inet_pton(AF_INET, host.c_str(), &v4) == 1) {
    const auto first_octet = static_cast<unsigned char>(ntohl(v4.s_addr) >> 24U);
    if (first_octet != 127U) {  // 127.0.0.0/8
      throw LoopbackRequiredError(host + " is not a loopback address; use 127.0.0.1 or ::1");
    }
    inet_ntop(AF_INET, &v4, text.data(), text.size());
    return text.data();
  }
  in6_addr v6{};
  if (inet_pton(AF_INET6, host.c_str(), &v6) == 1) {
    const in6_addr loopback = IN6ADDR_LOOPBACK_INIT;
    if (std::memcmp(&v6, &loopback, sizeof(v6)) != 0) {
      throw LoopbackRequiredError(host + " is not a loopback address; use 127.0.0.1 or ::1");
    }
    return "::1";
  }
  throw LoopbackRequiredError("'" + host + "' is not a literal IP address; use 127.0.0.1 or ::1");
}

std::string endpoint(const std::string& address, std::uint16_t port) {
  const bool v6 = address.find(':') != std::string::npos;
  return (v6 ? "[" + address + "]" : address) + ":" + std::to_string(port);
}

}  // namespace

v1::VisionEvidence to_evidence(const FaceAnalysis& analysis) {
  v1::VisionEvidence evidence;
  evidence.set_frame_id(analysis.frame_id);
  set_timestamp(*evidence.mutable_captured_at(), analysis.captured_at);
  evidence.set_face_count(static_cast<std::uint32_t>(face_count(analysis)));
  evidence.set_model_id(analysis.model_id);
  evidence.set_model_version(analysis.model_version);
  evidence.set_detector_id(analysis.detector_id);
  evidence.set_liveness_method(contract_value(analysis.liveness.method));
  evidence.set_liveness_score(static_cast<float>(analysis.liveness.score));
  if (face_count(analysis) == 1 && analysis.embedding && analysis.quality) {
    const Box& box = analysis.detections.front().box;
    v1::BoundingBox& bbox = *evidence.mutable_bbox();
    bbox.set_x(static_cast<float>(box.x));
    bbox.set_y(static_cast<float>(box.y));
    bbox.set_width(static_cast<float>(box.width));
    bbox.set_height(static_cast<float>(box.height));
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

PipelineEvidenceSource::PipelineEvidenceSource(std::unique_ptr<FrameSource> frames,
                                               FacePipeline pipeline)
    : frames_(std::move(frames)), pipeline_(std::move(pipeline)) {}

v1::VisionEvidence PipelineEvidenceSource::acquire(const std::string& /*station_id*/) {
  const std::scoped_lock guard(lock_);
  return to_evidence(pipeline_.analyze(frames_->read()));
}

SourceInfo PipelineEvidenceSource::describe() const {
  return {.detector_id = pipeline_.detector_id(),
          .model_id = pipeline_.model_id(),
          .model_version = pipeline_.model_version()};
}

struct VisionServer::State {
  std::unique_ptr<VisionServiceImpl> service;
  std::unique_ptr<grpc::Server> server;
  std::string address;
  std::uint16_t port = 0;
  bool stopped = false;
};

VisionServer::VisionServer(std::unique_ptr<State> state) : state_(std::move(state)) {}

VisionServer::~VisionServer() { shutdown(); }

std::unique_ptr<VisionServer> VisionServer::start(EvidenceSource& source, const std::string& host,
                                                  std::uint16_t port) {
  auto state = std::make_unique<State>();
  state->address = require_loopback(host);
  state->service = std::make_unique<VisionServiceImpl>(source);
  const std::string listen_on = endpoint(state->address, port);
  grpc::ServerBuilder builder;
  // SO_REUSEPORT off: another process must not be able to share the port (T6).
  builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
  int selected = 0;
  builder.AddListeningPort(listen_on, grpc::InsecureServerCredentials(), &selected);
  builder.RegisterService(state->service.get());
  state->server = builder.BuildAndStart();
  if (!state->server || selected == 0) {
    throw ServiceStartError("cannot listen on " + listen_on);
  }
  state->port = static_cast<std::uint16_t>(selected);
  return std::unique_ptr<VisionServer>(new VisionServer(std::move(state)));
}

std::string VisionServer::address() const { return endpoint(state_->address, state_->port); }

std::uint16_t VisionServer::port() const { return state_->port; }

void VisionServer::wait() { state_->server->Wait(); }

void VisionServer::shutdown() {
  if (state_ && state_->server && !state_->stopped) {
    state_->stopped = true;
    state_->server->Shutdown();
  }
}

}  // namespace vaultgate::vision
