// Sequence capture for a liveness challenge: replays proto/testdata/liveness_capture.json, the
// scripted captures of the Python service, and drives cancellation and locking over gRPC.

#include "vaultgate/vision/challenge.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <grpcpp/client_context.h>
#include <grpcpp/create_channel.h>
#include <grpcpp/security/credentials.h>
#include <grpcpp/support/status.h>
#include <grpcpp/support/status_code_enum.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include "support.hpp"
#include "vaultgate/v1/evidence.pb.h"
#include "vaultgate/v1/vision_service.grpc.pb.h"
#include "vaultgate/v1/vision_service.pb.h"
#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/face_pipeline.hpp"
#include "vaultgate/vision/pipeline.hpp"
#include "vaultgate/vision/service.hpp"

namespace vv = vaultgate::vision;
namespace v1 = vaultgate::v1;
using nlohmann::json;
using std::chrono::milliseconds;

namespace {

const std::chrono::system_clock::time_point kEpoch{std::chrono::seconds(1'700'000'000)};

struct ScriptedFrame {
  int at_ms = 0;
  std::vector<vv::Detection> faces;
  std::vector<float> embedding;
};

// Camera, models and clock of one capture. The source under test shares it with the test.
struct Script {
  std::vector<ScriptedFrame> frames;
  bool landmarks = true;
  std::function<void(std::size_t)> on_read = [](std::size_t) {};
  std::atomic<std::size_t> reads = 0;
  std::atomic<int> discards = 0;
  std::atomic<int> embeds = 0;
  std::atomic<int> now_ms = 0;
};

using SharedScript = std::shared_ptr<Script>;

class ScriptedCamera final : public vv::FrameSource {
 public:
  explicit ScriptedCamera(SharedScript script) : script_(std::move(script)) {}
  vv::Frame read() override {
    const std::size_t n = script_->reads;
    script_->on_read(n);
    if (n >= script_->frames.size()) {
      throw vv::AcquisitionError("the script is over");
    }
    ++script_->reads;
    script_->now_ms = script_->frames[n].at_ms;
    // The value of a frame is its index: the fakes read it back.
    return {.image = cv::Mat(480, 640, CV_8UC3, cv::Scalar::all(static_cast<double>(n))),
            .frame_id = "frame-" + std::to_string(n),
            .captured_at = kEpoch + milliseconds(script_->frames[n].at_ms),
            .source = "script"};
  }
  void discard_buffered() override {
    EXPECT_EQ(script_->reads, 0U) << "frames must be discarded before the first one is recorded";
    ++script_->discards;
  }

 private:
  SharedScript script_;
};

std::size_t index_of(const cv::Mat& image) { return image.at<cv::Vec3b>(0, 0)[0]; }

class ScriptedDetector final : public vv::Detector {
 public:
  explicit ScriptedDetector(SharedScript script) : script_(std::move(script)) {}
  std::vector<vv::Detection> detect(const cv::Mat& frame) override {
    return script_->frames.at(index_of(frame)).faces;
  }
  [[nodiscard]] std::string detector_id() const override { return "toy_det"; }
  [[nodiscard]] bool reports_landmarks() const override { return script_->landmarks; }

 private:
  SharedScript script_;
};

class ScriptedEmbedder final : public vv::Embedder {
 public:
  explicit ScriptedEmbedder(SharedScript script) : script_(std::move(script)) {}
  std::vector<float> embed(const vv::FaceCrop& face) override {
    ++script_->embeds;
    return script_->frames.at(index_of(face.image)).embedding;
  }
  [[nodiscard]] std::string model_id() const override { return "toy_model"; }
  [[nodiscard]] std::string model_version() const override { return "1"; }

 private:
  SharedScript script_;
};

// Claims liveness for every frame, which a challenge must never repeat.
class BoastfulChecker final : public vv::LivenessChecker {
 public:
  vv::LivenessResult check(const vv::Frame& /*frame*/, const vv::Detection& /*face*/) override {
    return {.method = vv::LivenessMethod::kActiveChallenge, .score = 1.0};
  }
};

std::unique_ptr<vv::PipelineEvidenceSource> source_of(const SharedScript& script) {
  vv::FacePipelineParts parts;
  parts.detector = std::make_unique<ScriptedDetector>(script);
  parts.embedder = std::make_unique<ScriptedEmbedder>(script);
  parts.liveness = std::make_unique<BoastfulChecker>();
  return std::make_unique<vv::PipelineEvidenceSource>(
      std::make_unique<ScriptedCamera>(script), vv::FacePipeline(std::move(parts)),
      [script] { return std::chrono::steady_clock::time_point(milliseconds(script->now_ms)); });
}

bool never() { return false; }

// --- the shared scenarios -------------------------------------------------------------------

json vectors() {
  return vv::testing::load_json(vv::testing::kRepo / "proto" / "testdata" /
                                "liveness_capture.json");
}

vv::Detection detection_of(const json& face) {
  const json& box = face["box"];
  vv::Detection detection{.box = {.x = box[0], .y = box[1], .width = box[2], .height = box[3]},
                          .score = 0.95,
                          .landmarks = std::nullopt};
  if (!face["landmarks"].is_null()) {
    vv::Landmarks points{};
    for (std::size_t i = 0; i < points.size(); ++i) {
      points.at(i) = {face["landmarks"][i][0].get<float>(), face["landmarks"][i][1].get<float>()};
    }
    detection.landmarks = points;
  }
  return detection;
}

SharedScript script_of(const json& scenario) {
  auto script = std::make_shared<Script>();
  for (const json& frame : scenario["frames"]) {
    ScriptedFrame scripted{.at_ms = frame["at_ms"], .faces = {}, .embedding = frame["embedding"]};
    for (const json& face : frame["faces"]) {
      scripted.faces.push_back(detection_of(face));
    }
    script->frames.push_back(std::move(scripted));
  }
  return script;
}

v1::LivenessChallenge challenge_of(const json& entry) {
  v1::LivenessChallenge challenge;
  for (const int turn : entry["turns"]) {
    challenge.add_turns(static_cast<v1::HeadTurn>(turn));
  }
  challenge.set_max_duration_ms(entry["max_duration_ms"]);
  return challenge;
}

v1::LivenessChallenge left_turn(std::uint32_t max_duration_ms = 8000) {
  v1::LivenessChallenge challenge;
  challenge.add_turns(v1::HEAD_TURN_LEFT);
  challenge.set_max_duration_ms(max_duration_ms);
  return challenge;
}

std::vector<float> values(const google::protobuf::RepeatedField<float>& field) {
  return {field.begin(), field.end()};
}

void expect_point(const v1::Point& actual, const cv::Point2f& expected) {
  EXPECT_FLOAT_EQ(actual.x(), expected.x);
  EXPECT_FLOAT_EQ(actual.y(), expected.y);
}

void expect_frame(const v1::LivenessFrame& actual, const ScriptedFrame& scripted, int started_ms,
                  bool key_frame) {
  EXPECT_EQ(static_cast<int>(actual.offset_ms()), scripted.at_ms - started_ms);
  EXPECT_EQ(actual.face_count(), scripted.faces.size());
  EXPECT_EQ(values(actual.embedding()), key_frame ? scripted.embedding : std::vector<float>{});
  const bool one_face = scripted.faces.size() == 1;
  ASSERT_EQ(actual.has_bbox(), one_face);
  ASSERT_EQ(actual.has_landmarks(), one_face);
  if (one_face) {
    const vv::Detection& face = scripted.faces.front();
    EXPECT_FLOAT_EQ(actual.bbox().x(), static_cast<float>(face.box.x));
    EXPECT_FLOAT_EQ(actual.bbox().y(), static_cast<float>(face.box.y));
    EXPECT_FLOAT_EQ(actual.bbox().width(), static_cast<float>(face.box.width));
    EXPECT_FLOAT_EQ(actual.bbox().height(), static_cast<float>(face.box.height));
    const vv::Landmarks points = face.landmarks.value_or(vv::Landmarks{});
    expect_point(actual.landmarks().right_eye(), points[0]);
    expect_point(actual.landmarks().left_eye(), points[1]);
    expect_point(actual.landmarks().nose(), points[2]);
    expect_point(actual.landmarks().right_mouth(), points[3]);
    expect_point(actual.landmarks().left_mouth(), points[4]);
  }
}

std::int64_t millis(const google::protobuf::Timestamp& stamp) {
  return (stamp.seconds() * 1000) + (stamp.nanos() / 1'000'000);
}

std::int64_t script_millis(int at_ms) {
  return std::chrono::duration_cast<milliseconds>(kEpoch.time_since_epoch()).count() + at_ms;
}

void replay(const json& scenario) {
  const SharedScript script = script_of(scenario);
  const v1::LivenessChallenge challenge = challenge_of(scenario);
  const v1::VisionEvidence evidence = source_of(script)->record("door-1", challenge, never);

  EXPECT_EQ(script->reads, scenario["reads"].get<std::size_t>());
  EXPECT_EQ(script->discards, 1);
  const v1::LivenessTrace& trace = evidence.liveness_trace();
  EXPECT_EQ(trace.challenge().SerializeAsString(), challenge.SerializeAsString());
  const int started_ms = script->frames.front().at_ms;
  EXPECT_EQ(millis(trace.started_at()), script_millis(started_ms));

  const std::vector<std::size_t> recorded = scenario["trace"];
  const std::vector<std::size_t> key_frames = scenario["key_frames"];
  ASSERT_EQ(static_cast<std::size_t>(trace.frames_size()), recorded.size());
  for (int i = 0; i < trace.frames_size(); ++i) {
    const std::size_t n = recorded[static_cast<std::size_t>(i)];
    SCOPED_TRACE("frame " + std::to_string(n));
    expect_frame(trace.frames(i), script->frames[n], started_ms,
                 std::ranges::find(key_frames, n) != key_frames.end());
  }

  // The evidence describes the last recorded frame and claims nothing about liveness.
  const std::size_t last = recorded.back();
  EXPECT_EQ(evidence.frame_id(), "frame-" + std::to_string(last));
  EXPECT_EQ(millis(evidence.captured_at()), script_millis(script->frames[last].at_ms));
  EXPECT_EQ(evidence.face_count(), script->frames[last].faces.size());
  EXPECT_EQ(values(evidence.embedding()), values(trace.frames().rbegin()->embedding()));
  EXPECT_EQ(evidence.liveness_method(), v1::LIVENESS_METHOD_NONE);
  EXPECT_EQ(evidence.liveness_score(), 0.0F);
  if (evidence.face_count() == 1) {
    EXPECT_FLOAT_EQ(evidence.quality().brightness(), static_cast<float>(last));
  }
}

TEST(LivenessCapture, EveryScenarioIsRecordedAsThePythonServiceRecordsIt) {
  const json document = vectors();
  ASSERT_GE(document["scenarios"].size(), 16U);
  for (const json& scenario : document["scenarios"]) {
    SCOPED_TRACE(scenario["name"].get<std::string>());
    replay(scenario);
  }
}

// A subject who never moves, one frame per millisecond.
SharedScript still_subject(std::size_t frames) {
  SharedScript script = script_of(vectors()["scenarios"][0]);
  const ScriptedFrame frontal = script->frames.front();
  script->frames.assign(frames, frontal);
  for (std::size_t n = 0; n < frames; ++n) {
    script->frames[n].at_ms = static_cast<int>(n);
  }
  return script;
}

// --- stopping -------------------------------------------------------------------------------

TEST(LivenessCapture, AStoppedCaptureYieldsNothingAndFreesTheCamera) {
  for (const std::size_t stop_at : {0U, 1U, 7U}) {
    SCOPED_TRACE(stop_at);
    const SharedScript script = still_subject(20);
    const auto source = source_of(script);
    EXPECT_THROW(
        (void)source->record("door-1", left_turn(), [&] { return script->reads >= stop_at; }),
        vv::CaptureStoppedError);
    EXPECT_EQ(script->reads, stop_at);
    EXPECT_EQ(script->embeds, 0);
    EXPECT_EQ(source->acquire("door-1").face_count(), 1U);
  }
}

TEST(LivenessCapture, TheCallerIsCheckedBeforeEveryEmbedding) {
  const json scenario = vectors()["scenarios"][0];
  const v1::LivenessChallenge challenge = challenge_of(scenario);
  const SharedScript after_last_frame = script_of(scenario);
  const std::size_t reads = scenario["reads"];
  EXPECT_THROW((void)source_of(after_last_frame)
                   ->record("door-1", challenge, [&] { return after_last_frame->reads == reads; }),
               vv::CaptureStoppedError);
  EXPECT_EQ(after_last_frame->embeds, 0);

  const SharedScript midway = script_of(scenario);
  EXPECT_THROW(
      (void)source_of(midway)->record("door-1", challenge, [&] { return midway->embeds >= 2; }),
      vv::CaptureStoppedError);
  EXPECT_EQ(midway->embeds, 2);
}

TEST(LivenessCapture, ACameraThatFailsMidwayIsReportedAndFreed) {
  const SharedScript script = still_subject(5);
  const auto source = source_of(script);
  EXPECT_THROW((void)source->record("door-1", left_turn(), never), vv::AcquisitionError);
  // The script is over, so the error is the camera's again: the lock did not block.
  EXPECT_THROW((void)source->acquire("door-1"), vv::AcquisitionError);
}

TEST(LivenessCapture, ADetectorWithoutLandmarksIsRefusedBeforeTheCameraIsTouched) {
  const SharedScript script = still_subject(5);
  script->landmarks = false;
  EXPECT_THROW((void)source_of(script)->record("door-1", left_turn(), never), vv::ModelError);
  EXPECT_EQ(script->reads, 0U);
  EXPECT_EQ(script->discards, 0);
}

TEST(NoseParallax, IsPositiveTowardsTheSubjectsLeftAndUnknownWhenDegenerate) {
  const vv::Landmarks turned{cv::Point2f{0, 0}, {10, 0}, {7, 5}, {0, 10}, {10, 10}};
  EXPECT_NEAR(vv::nose_parallax(turned).value_or(0), 0.2, 1e-9);
  vv::Landmarks points{};
  points.fill({10, 10});
  EXPECT_FALSE(vv::nose_parallax(points).has_value());
  points[0] = {std::numeric_limits<float>::quiet_NaN(), 0};
  EXPECT_FALSE(vv::nose_parallax(points).has_value());
}

// --- through the service --------------------------------------------------------------------

// A gate the scripted camera waits at, so a test controls when a read returns.
class Gate {
 public:
  void wait() {
    std::unique_lock guard(mutex_);
    reached_ = true;
    changed_.notify_all();
    changed_.wait_for(guard, std::chrono::seconds(10), [this] { return open_; });
  }
  bool wait_until_reached() {
    std::unique_lock guard(mutex_);
    return changed_.wait_for(guard, std::chrono::seconds(5), [this] { return reached_; });
  }
  void open() {
    const std::scoped_lock guard(mutex_);
    open_ = true;
    changed_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
  bool reached_ = false;
  bool open_ = false;
};

class ChallengeServiceTest : public ::testing::Test {
 protected:
  void serve(const SharedScript& script) { serve_source(source_of(script)); }

  void serve_source(std::unique_ptr<vv::EvidenceSource> source) {
    stub_.reset();
    server_.reset();
    source_ = std::move(source);
    server_ = vv::VisionServer::start(*source_, "127.0.0.1", 0);
    stub_ = v1::VisionService::NewStub(
        grpc::CreateChannel(server_->address(), grpc::InsecureChannelCredentials()));
  }

  grpc::Status acquire(const std::optional<v1::LivenessChallenge>& challenge,
                       v1::VisionEvidence& evidence, milliseconds timeout = milliseconds(5000)) {
    grpc::ClientContext context;
    return acquire(context, challenge, evidence, timeout);
  }

  grpc::Status acquire(grpc::ClientContext& context,
                       const std::optional<v1::LivenessChallenge>& challenge,
                       v1::VisionEvidence& evidence, milliseconds timeout) {
    context.set_deadline(std::chrono::system_clock::now() + timeout);
    v1::AcquireRequest request;
    request.set_challenge_nonce(std::string(32, 'n'));
    request.set_station_id("door-1");
    if (challenge) {
      *request.mutable_liveness_challenge() = *challenge;
    }
    v1::AcquireResponse response;
    const grpc::Status status = stub_->Acquire(&context, request, &response);
    evidence = response.evidence();
    return status;
  }

  // The camera answers a plain request, so its lock was released.
  void expect_camera_free() {
    v1::VisionEvidence evidence;
    const grpc::Status status = acquire(std::nullopt, evidence, milliseconds(2000));
    EXPECT_TRUE(status.ok()) << status.error_message();
    EXPECT_EQ(evidence.face_count(), 1U);
  }

  vv::VisionServer& server() { return *server_; }

 private:
  std::unique_ptr<vv::EvidenceSource> source_;
  std::unique_ptr<vv::VisionServer> server_;
  std::unique_ptr<v1::VisionService::Stub> stub_;
};

// A subject who never moves, on a camera that takes real time per frame.
SharedScript slow_camera() {
  SharedScript script = still_subject(250);
  script->on_read = [](std::size_t) { std::this_thread::sleep_for(milliseconds(20)); };
  return script;
}

TEST_F(ChallengeServiceTest, ChallengesAreAcceptedOrRefusedAsByThePythonService) {
  const json document = vectors();
  ASSERT_GE(document["requests"].size(), 9U);
  for (const json& entry : document["requests"]) {
    SCOPED_TRACE(entry["name"].get<std::string>());
    // A script that ends at once: an accepted request reaches the camera and fails there.
    const auto script = std::make_shared<Script>();
    serve(script);
    v1::VisionEvidence evidence;
    const bool accepted = entry["accepted"];
    EXPECT_EQ(acquire(challenge_of(entry), evidence).error_code(),
              accepted ? grpc::StatusCode::UNAVAILABLE : grpc::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(script->discards, accepted ? 1 : 0);
  }
  const SharedScript script = still_subject(5);
  serve(script);
  v1::VisionEvidence evidence;
  EXPECT_EQ(acquire(v1::LivenessChallenge{}, evidence).error_code(),
            grpc::StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(script->reads, 0U);
}

TEST_F(ChallengeServiceTest, AChallengeReturnsATraceAndAPlainRequestDoesNot) {
  const json scenario = vectors()["scenarios"][0];
  const SharedScript script = script_of(scenario);
  serve(script);
  v1::VisionEvidence evidence;
  ASSERT_TRUE(acquire(challenge_of(scenario), evidence).ok());
  EXPECT_EQ(static_cast<std::size_t>(evidence.liveness_trace().frames_size()),
            scenario["trace"].size());
  EXPECT_EQ(evidence.station_id(), "door-1");

  const SharedScript plain = script_of(scenario);
  serve(plain);
  ASSERT_TRUE(acquire(std::nullopt, evidence).ok());
  EXPECT_FALSE(evidence.has_liveness_trace());
  EXPECT_EQ(evidence.frame_id(), "frame-0");
  EXPECT_EQ(plain->reads, 1U);
  EXPECT_EQ(plain->discards, 0);
}

TEST_F(ChallengeServiceTest, ADetectorWithoutLandmarksIsUnavailable) {
  const SharedScript script = still_subject(5);
  script->landmarks = false;
  serve(script);
  v1::VisionEvidence evidence;
  const grpc::Status status = acquire(left_turn(), evidence);
  EXPECT_EQ(status.error_code(), grpc::StatusCode::UNAVAILABLE);
  EXPECT_EQ(status.error_message(),
            "toy_det reports no landmarks, so it cannot serve a liveness challenge");
}

// Answers single frames only.
class PlainSource final : public vv::EvidenceSource {
 public:
  v1::VisionEvidence acquire(const std::string& /*station_id*/) override {
    v1::VisionEvidence evidence;
    evidence.set_face_count(1);
    return evidence;
  }
  [[nodiscard]] vv::SourceInfo describe() const override { return {}; }
};

TEST_F(ChallengeServiceTest, ASourceThatCannotRecordAnswersWithoutATrace) {
  serve_source(std::make_unique<PlainSource>());
  v1::VisionEvidence evidence;
  ASSERT_TRUE(acquire(left_turn(), evidence).ok());
  EXPECT_EQ(evidence.face_count(), 1U);
  EXPECT_FALSE(evidence.has_liveness_trace());
}

TEST_F(ChallengeServiceTest, APassedDeadlineStopsTheCaptureAndFreesTheCamera) {
  const SharedScript script = slow_camera();
  serve(script);
  v1::VisionEvidence evidence;
  EXPECT_EQ(acquire(left_turn(), evidence, milliseconds(300)).error_code(),
            grpc::StatusCode::DEADLINE_EXCEEDED);
  expect_camera_free();
  EXPECT_LT(script->reads, 100U);
}

TEST_F(ChallengeServiceTest, ACancelledCallStopsTheCaptureAndFreesTheCamera) {
  const SharedScript script = slow_camera();
  auto recording = std::make_shared<Gate>();
  recording->open();
  script->on_read = [recording](std::size_t n) {
    if (n == 3) {
      recording->wait();
    }
    std::this_thread::sleep_for(milliseconds(20));
  };
  serve(script);
  grpc::ClientContext context;
  grpc::Status status;
  std::thread call([&] {
    v1::VisionEvidence evidence;
    status = acquire(context, left_turn(), evidence, milliseconds(30'000));
  });
  EXPECT_TRUE(recording->wait_until_reached());
  context.TryCancel();
  call.join();
  EXPECT_EQ(status.error_code(), grpc::StatusCode::CANCELLED);
  expect_camera_free();
  EXPECT_LT(script->reads, 100U);
}

TEST(LivenessCapture, ARequestGivesUpWaitingForABusyCamera) {
  const SharedScript script = still_subject(5);
  Gate gate;
  script->on_read = [&gate](std::size_t) { gate.wait(); };
  const auto source = source_of(script);
  std::thread busy([&] { (void)source->acquire("door-1"); });
  EXPECT_TRUE(gate.wait_until_reached());
  int polls = 0;
  EXPECT_THROW((void)source->record("door-1", left_turn(), [&polls] { return ++polls > 2; }),
               vv::CaptureStoppedError);
  EXPECT_EQ(polls, 3);
  EXPECT_EQ(script->discards, 0);
  gate.open();
  busy.join();
}

TEST_F(ChallengeServiceTest, ShuttingDownDoesNotWaitForTheWholeCapture) {
  const SharedScript script = slow_camera();
  auto recording = std::make_shared<Gate>();
  recording->open();
  script->on_read = [recording](std::size_t) {
    recording->wait();
    std::this_thread::sleep_for(milliseconds(20));
  };
  serve(script);
  grpc::Status status;
  std::thread call([&] {
    v1::VisionEvidence evidence;
    status = acquire(left_turn(), evidence, milliseconds(30'000));
  });
  EXPECT_TRUE(recording->wait_until_reached());
  server().shutdown();
  call.join();
  EXPECT_FALSE(status.ok());
  EXPECT_LT(script->reads, 200U) << "the script lasts 5 s, the grace period 1 s";
}

}  // namespace
