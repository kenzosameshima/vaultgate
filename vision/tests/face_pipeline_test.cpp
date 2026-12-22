// FacePipeline::analyze with a scripted detector and embedder: what reaches each phase and
// what the analysis records for zero, one and several faces. Real models are covered by
// pipeline_test.cpp and, on real faces, by the LFW parity check.

#include "vaultgate/vision/face_pipeline.hpp"

#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "support.hpp"

namespace vv = vaultgate::vision;
using vv::testing::pattern;

namespace {

// What the fakes saw, shared with the test after the pipeline owns them.
struct Seen {
  std::vector<cv::Mat> detector_inputs;
  std::vector<vv::FaceCrop> embedder_inputs;
  int liveness_checks = 0;
};

class ScriptedDetector final : public vv::Detector {
 public:
  ScriptedDetector(std::shared_ptr<Seen> seen, std::vector<vv::Detection> detections)
      : seen_(std::move(seen)), detections_(std::move(detections)) {}
  std::vector<vv::Detection> detect(const cv::Mat& frame) override {
    seen_->detector_inputs.push_back(frame.clone());
    return detections_;
  }
  [[nodiscard]] std::string detector_id() const override { return "scripted_detector"; }
  [[nodiscard]] bool reports_landmarks() const override { return true; }

 private:
  std::shared_ptr<Seen> seen_;
  std::vector<vv::Detection> detections_;
};

class ScriptedEmbedder final : public vv::Embedder {
 public:
  explicit ScriptedEmbedder(std::shared_ptr<Seen> seen) : seen_(std::move(seen)) {}
  std::vector<float> embed(const vv::FaceCrop& face) override {
    seen_->embedder_inputs.push_back({face.image.clone(), face.aligned});
    return {0.25F, -0.5F, 1.0F};
  }
  [[nodiscard]] std::string model_id() const override { return "scripted_model"; }
  [[nodiscard]] std::string model_version() const override { return "7"; }

 private:
  std::shared_ptr<Seen> seen_;
};

class CountingLiveness final : public vv::LivenessChecker {
 public:
  explicit CountingLiveness(std::shared_ptr<Seen> seen) : seen_(std::move(seen)) {}
  vv::LivenessResult check(const vv::Frame& /*frame*/, const vv::Detection& /*face*/) override {
    ++seen_->liveness_checks;
    return {vv::LivenessMethod::kBlink, 0.75};
  }

 private:
  std::shared_ptr<Seen> seen_;
};

// A frontal face with the alignment template's landmarks scaled into its box.
vv::Detection face_at(double x, double y, double side) {
  const double s = side / 112;
  const vv::Landmarks points{
      cv::Point2f{static_cast<float>(x + 38.2946 * s), static_cast<float>(y + 51.6963 * s)},
      {static_cast<float>(x + 73.5318 * s), static_cast<float>(y + 51.5014 * s)},
      {static_cast<float>(x + 56.0252 * s), static_cast<float>(y + 71.7366 * s)},
      {static_cast<float>(x + 41.5493 * s), static_cast<float>(y + 92.3655 * s)},
      {static_cast<float>(x + 70.7299 * s), static_cast<float>(y + 92.2041 * s)}};
  return {{x, y, side, side}, 0.95, points};
}

vv::FacePipeline pipeline(const std::shared_ptr<Seen>& seen, std::vector<vv::Detection> faces,
                          vv::PreprocessingChain frame_steps = {},
                          vv::PreprocessingChain face_steps = {}, bool liveness = false) {
  vv::FacePipelineParts parts{
      .detector = std::make_unique<ScriptedDetector>(seen, std::move(faces)),
      .embedder = std::make_unique<ScriptedEmbedder>(seen),
      .aligner = vv::FaceAligner{},
      .frame_steps = std::move(frame_steps),
      .face_steps = std::move(face_steps),
      .liveness = liveness ? std::make_unique<CountingLiveness>(seen) : nullptr};
  return vv::FacePipeline(std::move(parts));
}

vv::Frame frame_of(const cv::Mat& image) { return vv::new_frame(image, "file:test.png"); }

TEST(FacePipeline, OneFaceIsAlignedEmbeddedAndMeasured) {
  auto seen = std::make_shared<Seen>();
  const vv::Detection face = face_at(100, 60, 112);
  auto p = pipeline(seen, {face});
  const vv::Frame frame = frame_of(pattern(320, 240, 1));

  const vv::FaceAnalysis analysis = p.analyze(frame);

  EXPECT_EQ(analysis.frame_id, frame.frame_id);
  EXPECT_EQ(analysis.captured_at, frame.captured_at);
  EXPECT_EQ(vv::face_count(analysis), 1U);
  ASSERT_TRUE(analysis.embedding.has_value());
  EXPECT_EQ(*analysis.embedding, (std::vector<float>{0.25F, -0.5F, 1.0F}));
  ASSERT_EQ(seen->embedder_inputs.size(), 1U);
  EXPECT_TRUE(seen->embedder_inputs[0].aligned);
  EXPECT_EQ(seen->embedder_inputs[0].image.size(), cv::Size(112, 112));
  ASSERT_TRUE(analysis.quality.has_value());
  const vv::Quality expected = vv::measure_quality(frame.image, face);
  EXPECT_DOUBLE_EQ(analysis.quality->sharpness, expected.sharpness);
  EXPECT_DOUBLE_EQ(analysis.quality->face_size_px, 112.0);
  EXPECT_EQ(analysis.detector_id, "scripted_detector");
  EXPECT_EQ(analysis.model_id, "scripted_model");
  EXPECT_EQ(analysis.model_version, "7");
}

TEST(FacePipeline, NoFaceOrSeveralFacesYieldNoEmbedding) {
  for (const auto& faces :
       {std::vector<vv::Detection>{},
        std::vector<vv::Detection>{face_at(10, 10, 80), face_at(150, 20, 80)}}) {
    auto seen = std::make_shared<Seen>();
    auto p = pipeline(seen, faces, {}, {}, /*liveness=*/true);
    const vv::FaceAnalysis analysis = p.analyze(frame_of(pattern(320, 240, 1)));
    EXPECT_EQ(vv::face_count(analysis), faces.size());
    EXPECT_FALSE(analysis.embedding.has_value());
    EXPECT_FALSE(analysis.quality.has_value());
    EXPECT_EQ(analysis.liveness.method, vv::LivenessMethod::kNone);
    EXPECT_TRUE(seen->embedder_inputs.empty());
    EXPECT_EQ(seen->liveness_checks, 0);
    EXPECT_EQ(analysis.model_id, "scripted_model") << "ids are recorded even without a face";
  }
}

TEST(FacePipeline, FrameStepsFeedDetectionWhileQualityUsesTheRawFrame) {
  auto seen = std::make_shared<Seen>();
  const vv::Detection face = face_at(100, 60, 112);
  vv::PreprocessingChain brighten({vv::GammaStep{2.0}});
  auto p = pipeline(seen, {face}, brighten);
  const vv::Frame frame = frame_of(pattern(320, 240, 1));

  const vv::FaceAnalysis analysis = p.analyze(frame);

  ASSERT_EQ(seen->detector_inputs.size(), 1U);
  EXPECT_EQ(cv::norm(seen->detector_inputs[0], brighten.apply(frame.image), cv::NORM_INF), 0.0);
  EXPECT_DOUBLE_EQ(analysis.quality->brightness, vv::measure_quality(frame.image, face).brightness);
  const vv::FaceCrop crop = vv::FaceAligner{}.align(brighten.apply(frame.image), face);
  EXPECT_EQ(cv::norm(seen->embedder_inputs[0].image, crop.image, cv::NORM_INF), 0.0)
      << "the crop is cut from the preprocessed frame";
}

TEST(FacePipeline, FaceStepsRunOnTheAlignedCrop) {
  auto seen = std::make_shared<Seen>();
  const vv::Detection face = face_at(100, 60, 112);
  vv::PreprocessingChain darken({vv::GammaStep{0.5}});
  auto p = pipeline(seen, {face}, {}, darken);
  const vv::Frame frame = frame_of(pattern(320, 240, 1));

  (void)p.analyze(frame);

  const vv::FaceCrop crop = vv::FaceAligner{}.align(frame.image, face);
  EXPECT_EQ(cv::norm(seen->embedder_inputs[0].image, darken.apply(crop.image), cv::NORM_INF), 0.0);
}

TEST(FacePipeline, LivenessDefaultsToTheStubThatNeverClaimsIt) {
  auto seen = std::make_shared<Seen>();
  auto p = pipeline(seen, {face_at(100, 60, 112)});
  EXPECT_EQ(p.analyze(frame_of(pattern(320, 240, 1))).liveness.method, vv::LivenessMethod::kNone);

  auto checked = std::make_shared<Seen>();
  auto q = pipeline(checked, {face_at(100, 60, 112)}, {}, {}, /*liveness=*/true);
  const vv::LivenessResult result = q.analyze(frame_of(pattern(320, 240, 1))).liveness;
  EXPECT_EQ(result.method, vv::LivenessMethod::kBlink);
  EXPECT_DOUBLE_EQ(result.score, 0.75);
  EXPECT_EQ(checked->liveness_checks, 1);
}

TEST(FacePipeline, TheSubjectIsTheLargestFaceAtTheImageCentre) {
  auto seen = std::make_shared<Seen>();
  const vv::Detection small_centre = face_at(140, 100, 60);  // contains (160, 120)
  const vv::Detection large_centre = face_at(100, 60, 112);  // contains (160, 120)
  const vv::Detection larger_aside = face_at(200, 10, 118);  // does not
  auto p = pipeline(seen, {small_centre, larger_aside, large_centre});

  const auto subject = p.embed_subject(pattern(320, 240, 1));

  ASSERT_TRUE(subject.has_value());
  EXPECT_DOUBLE_EQ(subject->second.box.x, 100.0);
  EXPECT_DOUBLE_EQ(subject->second.box.width, 112.0);
  EXPECT_EQ(subject->first, (std::vector<float>{0.25F, -0.5F, 1.0F}));
  ASSERT_EQ(seen->embedder_inputs.size(), 1U);
  EXPECT_TRUE(seen->embedder_inputs[0].aligned);
}

TEST(FacePipeline, NoFaceAtTheCentreMeansNoSubject) {
  auto seen = std::make_shared<Seen>();
  auto p = pipeline(seen, {face_at(0, 0, 50), face_at(250, 170, 60)});
  EXPECT_FALSE(p.embed_subject(pattern(320, 240, 1)).has_value());
  EXPECT_TRUE(seen->embedder_inputs.empty());
}

TEST(FacePipeline, ADetectorAndAnEmbedderAreRequired) {
  auto seen = std::make_shared<Seen>();
  const auto without_detector = [&seen] {
    vv::FacePipelineParts parts;
    parts.embedder = std::make_unique<ScriptedEmbedder>(seen);
    return vv::FacePipeline(std::move(parts));
  };
  const auto without_embedder = [&seen] {
    vv::FacePipelineParts parts;
    parts.detector = std::make_unique<ScriptedDetector>(seen, std::vector<vv::Detection>{});
    return vv::FacePipeline(std::move(parts));
  };
  EXPECT_THROW((void)without_detector(), std::invalid_argument);
  EXPECT_THROW((void)without_embedder(), std::invalid_argument);
}

}  // namespace
