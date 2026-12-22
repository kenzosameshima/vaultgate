// The VisionService over a real loopback gRPC channel with scripted evidence sources, and the
// FaceAnalysis -> VisionEvidence mapping. The Python process tests exercise the binary.

#include "vaultgate/vision/service.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <grpcpp/client_context.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>
#include <grpcpp/support/status.h>
#include <grpcpp/support/status_code_enum.h>
#include <gtest/gtest.h>

#include "vaultgate/v1/evidence.pb.h"
#include "vaultgate/v1/vision_service.grpc.pb.h"
#include "vaultgate/v1/vision_service.pb.h"
#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/evidence.hpp"
#include "vaultgate/vision/face_pipeline.hpp"
#include "vaultgate/vision/pipeline.hpp"
#include "vaultgate/vision/version.hpp"

namespace vv = vaultgate::vision;
namespace v1 = vaultgate::v1;

namespace {

// A call that throws `error`, for a failing source.
template <typename Error>
std::function<void()> throwing(const Error& error) {
  return [error] { throw error; };
}

// Returns fixed evidence, or runs the failure it was given.
class ScriptedSource final : public vv::EvidenceSource {
 public:
  ScriptedSource() = default;
  explicit ScriptedSource(std::function<void()> fail) : fail_(std::move(fail)) {}

  v1::VisionEvidence acquire(const std::string& /*station_id*/) override {
    if (fail_) {
      fail_();
    }
    v1::VisionEvidence evidence;
    evidence.set_frame_id("frame-1");
    evidence.mutable_captured_at()->set_seconds(1'700'000'000);
    evidence.set_face_count(1);
    evidence.set_model_id("scripted_model");
    evidence.set_liveness_method(v1::LIVENESS_METHOD_NONE);
    return evidence;
  }
  [[nodiscard]] vv::SourceInfo describe() const override {
    return {.detector_id = "scripted_detector", .model_id = "scripted_model", .model_version = "7"};
  }

 private:
  std::function<void()> fail_;
};

constexpr std::string_view kNonce = "ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ";  // 32 bytes

struct Call {
  std::string nonce{kNonce};
  std::string station = "vault-door-1";
};

class ServiceTest : public ::testing::Test {
 protected:
  void serve(vv::EvidenceSource& source) {
    server_ = vv::VisionServer::start(source, "127.0.0.1", 0);
    stub_ = v1::VisionService::NewStub(
        grpc::CreateChannel(server_->address(), grpc::InsecureChannelCredentials()));
  }

  grpc::Status acquire(const Call& call, v1::AcquireResponse& response) {
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
    v1::AcquireRequest request;
    request.set_challenge_nonce(call.nonce);
    request.set_station_id(call.station);
    return stub_->Acquire(&context, request, &response);
  }

  [[nodiscard]] const vv::VisionServer& server() const { return *server_; }
  [[nodiscard]] v1::VisionService::Stub& stub() const { return *stub_; }

 private:
  std::unique_ptr<vv::VisionServer> server_;
  std::unique_ptr<v1::VisionService::Stub> stub_;
};

TEST_F(ServiceTest, AcquireReturnsEvidenceBoundToTheRequest) {
  ScriptedSource source;
  serve(source);
  EXPECT_NE(server().port(), 0);
  EXPECT_EQ(server().address(), "127.0.0.1:" + std::to_string(server().port()));

  v1::AcquireResponse response;
  const grpc::Status status = acquire({}, response);

  ASSERT_TRUE(status.ok()) << status.error_message();
  EXPECT_EQ(response.evidence().challenge_nonce(), kNonce);
  EXPECT_EQ(response.evidence().station_id(), "vault-door-1");
  EXPECT_EQ(response.evidence().frame_id(), "frame-1");
  EXPECT_EQ(response.evidence().model_id(), "scripted_model");
}

TEST_F(ServiceTest, NoncesOutside16To64BytesAreInvalidArguments) {
  ScriptedSource source;
  serve(source);
  for (const std::size_t size : {0U, 5U, 15U, 65U}) {
    v1::AcquireResponse response;
    EXPECT_EQ(acquire({.nonce = std::string(size, 'n')}, response).error_code(),
              grpc::StatusCode::INVALID_ARGUMENT)
        << size << " bytes";
  }
  for (const std::size_t size : {16U, 64U}) {
    v1::AcquireResponse response;
    EXPECT_TRUE(acquire({.nonce = std::string(size, 'n')}, response).ok()) << size;
  }
}

TEST_F(ServiceTest, MalformedStationIdsAreInvalidArguments) {
  ScriptedSource source;
  serve(source);
  for (const std::string& station : {std::string{}, std::string("door 1"), std::string("../etc"),
                                     std::string("-door"), std::string(65, 'd')}) {
    v1::AcquireResponse response;
    EXPECT_EQ(acquire({.station = station}, response).error_code(),
              grpc::StatusCode::INVALID_ARGUMENT)
        << "'" << station << "'";
  }
  v1::AcquireResponse response;
  EXPECT_TRUE(acquire({.station = std::string(64, 'd')}, response).ok());
  EXPECT_TRUE(acquire({.station = "Door_2.east-wing"}, response).ok());
}

TEST_F(ServiceTest, CameraAndModelFailuresAreUnavailable) {
  ScriptedSource camera(throwing(vv::AcquisitionError("camera 0 not found")));
  serve(camera);
  v1::AcquireResponse response;
  const grpc::Status status = acquire({}, response);
  EXPECT_EQ(status.error_code(), grpc::StatusCode::UNAVAILABLE);
  EXPECT_NE(status.error_message().find("camera 0 not found"), std::string::npos);

  ScriptedSource model(throwing(vv::ModelError("model fails its integrity check")));
  serve(model);
  EXPECT_EQ(acquire({}, response).error_code(), grpc::StatusCode::UNAVAILABLE);
}

TEST_F(ServiceTest, UnexpectedFailuresAreInternalAndLeakNoDetails) {
  ScriptedSource broken(throwing(std::runtime_error(R"(C:\secret\models\key.bin)")));
  serve(broken);
  v1::AcquireResponse response;
  const grpc::Status status = acquire({}, response);
  EXPECT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
  EXPECT_EQ(status.error_message().find("secret"), std::string::npos) << status.error_message();
}

TEST_F(ServiceTest, GetInfoReportsTheContractAndTheModels) {
  ScriptedSource source;
  serve(source);
  grpc::ClientContext context;
  v1::GetInfoResponse info;
  ASSERT_TRUE(stub().GetInfo(&context, v1::GetInfoRequest{}, &info).ok());
  EXPECT_EQ(info.contract_version(), "vaultgate.v1");
  EXPECT_EQ(info.service_version(), std::string(vv::version()));
  EXPECT_EQ(info.detector_id(), "scripted_detector");
  EXPECT_EQ(info.model_id(), "scripted_model");
  EXPECT_EQ(info.model_version(), "7");
}

// --- FaceAnalysis -> VisionEvidence ---------------------------------------------------------

vv::FaceAnalysis analysis_with(std::vector<vv::Detection> detections) {
  vv::FaceAnalysis analysis;
  analysis.frame_id = "0123456789abcdef0123456789abcdef";
  analysis.captured_at = std::chrono::system_clock::time_point(std::chrono::seconds(1'700'000'123) +
                                                               std::chrono::microseconds(456'789));
  analysis.detections = std::move(detections);
  analysis.detector_id = "yunet_2023mar";
  analysis.model_id = "sface_2021dec";
  analysis.model_version = "0ba9fbfa01b5";
  return analysis;
}

// gRPC may cancel a call whose deadline passes an instant before the wall clock gets there.
TEST(StoppedByDeadline, CountsAStopJustBeforeTheDeadline) {
  using std::chrono::milliseconds;
  const auto now = std::chrono::system_clock::now();
  EXPECT_TRUE(vv::stopped_by_deadline(now, now - milliseconds(1)));
  EXPECT_TRUE(vv::stopped_by_deadline(now, now));
  EXPECT_TRUE(vv::stopped_by_deadline(now, now + milliseconds(20)));
  EXPECT_FALSE(vv::stopped_by_deadline(now, now + milliseconds(1000)));
  // A call without a deadline.
  EXPECT_FALSE(vv::stopped_by_deadline(now, std::chrono::system_clock::time_point::max()));
}

TEST(Evidence, OneFaceCarriesItsBoxEmbeddingQualityAndLiveness) {
  vv::FaceAnalysis analysis =
      analysis_with({{.box = {.x = 10.5, .y = 20.25, .width = 112, .height = 130}, .score = 0.97}});
  analysis.embedding = std::vector<float>{0.25F, -0.5F, 1.0F};
  analysis.quality = vv::Quality{.sharpness = 120.5,
                                 .brightness = 98.25,
                                 .contrast = 40.0,
                                 .face_size_px = 112,
                                 .yaw_deg = 3.5,
                                 .pitch_deg = -2.0,
                                 .roll_deg = std::nan("")};
  analysis.liveness = {.method = vv::LivenessMethod::kBlink, .score = 0.75};

  const v1::VisionEvidence e = vv::to_evidence(analysis);

  EXPECT_EQ(e.frame_id(), "0123456789abcdef0123456789abcdef");
  EXPECT_EQ(e.captured_at().seconds(), 1'700'000'123);
  EXPECT_EQ(e.captured_at().nanos(), 456'789'000);
  EXPECT_EQ(e.face_count(), 1U);
  ASSERT_TRUE(e.has_bbox());
  EXPECT_FLOAT_EQ(e.bbox().x(), 10.5F);
  EXPECT_FLOAT_EQ(e.bbox().y(), 20.25F);
  EXPECT_FLOAT_EQ(e.bbox().width(), 112.0F);
  EXPECT_FLOAT_EQ(e.bbox().height(), 130.0F);
  ASSERT_EQ(e.embedding_size(), 3);
  EXPECT_FLOAT_EQ(e.embedding(1), -0.5F);
  ASSERT_TRUE(e.has_quality());
  EXPECT_FLOAT_EQ(e.quality().sharpness(), 120.5F);
  EXPECT_FLOAT_EQ(e.quality().face_size_px(), 112.0F);
  EXPECT_FLOAT_EQ(e.quality().pitch_deg(), -2.0F);
  EXPECT_TRUE(std::isnan(e.quality().roll_deg())) << "unknown pose stays NaN, as in Python";
  EXPECT_EQ(e.liveness_method(), v1::LIVENESS_METHOD_BLINK);
  EXPECT_FLOAT_EQ(e.liveness_score(), 0.75F);
  EXPECT_EQ(e.detector_id(), "yunet_2023mar");
  EXPECT_EQ(e.model_id(), "sface_2021dec");
  EXPECT_EQ(e.model_version(), "0ba9fbfa01b5");
  EXPECT_TRUE(e.challenge_nonce().empty());
  EXPECT_TRUE(e.station_id().empty());
}

void expect_only_the_count_and_the_ids(std::size_t faces) {
  SCOPED_TRACE(std::to_string(faces) + " faces");
  const std::vector<vv::Detection> detections(
      faces, vv::Detection{.box = {.x = 0, .y = 0, .width = 50, .height = 50}, .score = 0.9});
  const v1::VisionEvidence e = vv::to_evidence(analysis_with(detections));
  EXPECT_EQ(e.face_count(), faces);
  EXPECT_FALSE(e.has_bbox());
  EXPECT_EQ(e.embedding_size(), 0);
  EXPECT_FALSE(e.has_quality());
  EXPECT_EQ(e.liveness_method(), v1::LIVENESS_METHOD_NONE);
  EXPECT_EQ(e.model_id(), "sface_2021dec");
}

TEST(Evidence, NoFaceOrSeveralFacesCarryOnlyTheCountAndTheIds) {
  expect_only_the_count_and_the_ids(0);
  expect_only_the_count_and_the_ids(2);
}

TEST(Evidence, EveryLivenessMethodHasItsContractValue) {
  vv::FaceAnalysis analysis = analysis_with({});
  analysis.liveness.method = vv::LivenessMethod::kNone;
  EXPECT_EQ(vv::to_evidence(analysis).liveness_method(), v1::LIVENESS_METHOD_NONE);
  analysis.liveness.method = vv::LivenessMethod::kActiveChallenge;
  EXPECT_EQ(vv::to_evidence(analysis).liveness_method(), v1::LIVENESS_METHOD_ACTIVE_CHALLENGE);
}

}  // namespace
