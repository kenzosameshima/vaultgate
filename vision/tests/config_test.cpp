// The pipeline configuration and model manifest loaders, and the factory built on them.
// The shipped files in config/ must load; malformed ones must be refused with the field
// named, as the Python reference does.

#include "vaultgate/vision/config.hpp"

#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <variant>

#include <gtest/gtest.h>

#include "support.hpp"

namespace vv = vaultgate::vision;
using vv::testing::kRepo;

namespace {

const std::string kMinimal = R"(
schema_version: 1
acquisition: {kind: webcam}
detector: {kind: yunet}
embedder: {kind: sface}
)";

// Expects parsing to fail with a message that contains `fragment`.
void expect_refused(const std::string& yaml, const std::string& fragment) {
  try {
    (void)vv::parse_pipeline_config(yaml, "test.yaml");
    ADD_FAILURE() << "accepted; expected an error mentioning " << fragment;
  } catch (const vv::ConfigError& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("test.yaml"), std::string::npos) << message;
    EXPECT_NE(message.find(fragment), std::string::npos) << message;
  }
}

TEST(PipelineConfig, TheShippedModernProfileLoads) {
  const vv::PipelineConfig config = vv::load_pipeline_config(kRepo / "config" / "pipeline.yaml");
  const auto* webcam = std::get_if<vv::WebcamOptions>(&config.acquisition);
  ASSERT_NE(webcam, nullptr);
  EXPECT_EQ(webcam->index, 0);
  EXPECT_EQ(webcam->backend, vv::CaptureBackend::kAuto);
  EXPECT_FALSE(webcam->width.has_value());
  EXPECT_TRUE(config.frame_steps.empty());
  EXPECT_TRUE(config.face_steps.empty());
  EXPECT_EQ(config.detector.model, "yunet_2023mar");
  EXPECT_FLOAT_EQ(config.detector.options.score_threshold, 0.8F);
  EXPECT_FLOAT_EQ(config.detector.options.nms_threshold, 0.3F);
  EXPECT_EQ(config.detector.options.top_k, 50);
  EXPECT_EQ(config.alignment.output_size, 112);
  EXPECT_DOUBLE_EQ(config.alignment.margin, 0.2);
  EXPECT_EQ(config.embedder.model, "sface_2021dec");
}

TEST(PipelineConfig, TheClassicProfileIsLeftToThePythonReference) {
  try {
    (void)vv::load_pipeline_config(kRepo / "config" / "pipeline.classic.yaml");
    ADD_FAILURE() << "the classic profile was accepted";
  } catch (const vv::ConfigError& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("detector.kind"), std::string::npos) << message;
    EXPECT_NE(message.find("haar"), std::string::npos) << message;
  }
}

TEST(PipelineConfig, DefaultsMatchThePythonModels) {
  const vv::PipelineConfig config = vv::parse_pipeline_config(kMinimal, "test.yaml");
  EXPECT_EQ(config.detector.model, "yunet_2023mar");
  EXPECT_EQ(config.alignment.output_size, 112);
  EXPECT_DOUBLE_EQ(config.alignment.margin, 0.2);
  EXPECT_EQ(config.embedder.model, "sface_2021dec");
}

TEST(PipelineConfig, EverySectionIsRead) {
  const vv::PipelineConfig config = vv::parse_pipeline_config(R"(
schema_version: 1
acquisition: {kind: directory, path: data/frames, loop: true}
preprocessing:
  frame:
    - {kind: gamma, gamma: 1.5}
    - {kind: denoise, method: nl_means, strength: 3}
  face:
    - {kind: clahe, clip_limit: 3, tile_grid: 4}
    - {kind: denoise}
detector: {kind: yunet, model: other_yunet, score_threshold: 0.6, nms_threshold: 0.4, top_k: 10}
alignment: {output_size: 112, margin: 0.5}
embedder: {kind: sface, model: other_sface}
)",
                                                              "test.yaml");
  const auto* directory = std::get_if<vv::DirectoryAcquisition>(&config.acquisition);
  ASSERT_NE(directory, nullptr);
  EXPECT_EQ(directory->path, std::filesystem::path("data/frames"));
  EXPECT_TRUE(directory->loop);
  ASSERT_EQ(config.frame_steps.size(), 2U);
  EXPECT_DOUBLE_EQ(std::get<vv::GammaStep>(config.frame_steps[0]).gamma, 1.5);
  const auto& nl_means = std::get<vv::DenoiseStep>(config.frame_steps[1]);
  EXPECT_EQ(nl_means.method, vv::DenoiseStep::Method::kNlMeans);
  EXPECT_DOUBLE_EQ(nl_means.strength, 3.0);
  ASSERT_EQ(config.face_steps.size(), 2U);
  const auto& clahe = std::get<vv::ClaheStep>(config.face_steps[0]);
  EXPECT_DOUBLE_EQ(clahe.clip_limit, 3.0);
  EXPECT_EQ(clahe.tile_grid, 4);
  const auto& bilateral = std::get<vv::DenoiseStep>(config.face_steps[1]);
  EXPECT_EQ(bilateral.method, vv::DenoiseStep::Method::kBilateral);
  EXPECT_DOUBLE_EQ(bilateral.strength, 5.0);
  EXPECT_EQ(config.detector.model, "other_yunet");
  EXPECT_FLOAT_EQ(config.detector.options.score_threshold, 0.6F);
  EXPECT_EQ(config.detector.options.top_k, 10);
  EXPECT_DOUBLE_EQ(config.alignment.margin, 0.5);
  EXPECT_EQ(config.embedder.model, "other_sface");

  const auto file = vv::parse_pipeline_config(
      R"(
schema_version: 1
acquisition: {kind: file, path: face.png}
detector: {kind: yunet}
embedder: {kind: sface}
)",
      "test.yaml");
  EXPECT_EQ(std::get<vv::ImageFileAcquisition>(file.acquisition).path,
            std::filesystem::path("face.png"));

  const auto webcam = vv::parse_pipeline_config(R"(
schema_version: 1
acquisition: {kind: webcam, index: 2, backend: dshow, width: 1280, height: 720}
detector: {kind: yunet}
embedder: {kind: sface}
)",
                                                "test.yaml");
  const auto& options = std::get<vv::WebcamOptions>(webcam.acquisition);
  EXPECT_EQ(options.index, 2);
  EXPECT_EQ(options.backend, vv::CaptureBackend::kDshow);
  EXPECT_EQ(options.width, 1280);
  EXPECT_EQ(options.height, 720);
}

TEST(PipelineConfig, MalformedFilesAreRefusedWithTheFieldNamed) {
  expect_refused("[1, 2]", "mapping");
  expect_refused("schema_version: [unclosed", "invalid YAML");
  expect_refused(kMinimal + "extra: 1\n", "extra: unknown key");
  expect_refused("acquisition: {kind: webcam}\ndetector: {kind: yunet}\nembedder: {kind: sface}\n",
                 "schema_version");
  expect_refused(
      "schema_version: 2\nacquisition: {kind: webcam}\ndetector: {kind: yunet}\n"
      "embedder: {kind: sface}\n",
      "schema_version");
  expect_refused("schema_version: 1\ndetector: {kind: yunet}\nembedder: {kind: sface}\n",
                 "acquisition");
  expect_refused(
      "schema_version: 1\nacquisition: {kind: webcam, index: -1}\ndetector: {kind: yunet}\n"
      "embedder: {kind: sface}\n",
      "acquisition.index");
  expect_refused(
      "schema_version: 1\nacquisition: {kind: webcam, backend: vfw}\ndetector: {kind: yunet}\n"
      "embedder: {kind: sface}\n",
      "acquisition.backend");
  expect_refused(
      "schema_version: 1\nacquisition: {kind: camera}\ndetector: {kind: yunet}\n"
      "embedder: {kind: sface}\n",
      "acquisition.kind");
  expect_refused(
      "schema_version: 1\nacquisition: {kind: file}\ndetector: {kind: yunet}\n"
      "embedder: {kind: sface}\n",
      "acquisition.path");
  expect_refused(
      "schema_version: 1\nacquisition: {kind: webcam, path: x}\n"
      "detector: {kind: yunet}\nembedder: {kind: sface}\n",
      "acquisition.path: unknown key");
  expect_refused(kMinimal + "preprocessing: {frame: [{kind: gamma, gamma: 0}]}\n",
                 "preprocessing.frame.0.gamma");
  expect_refused(kMinimal + "preprocessing: {face: [{kind: denoise, method: median}]}\n",
                 "preprocessing.face.0.method");
  expect_refused(kMinimal + "preprocessing: {face: [{kind: clahe, tile_grid: 33}]}\n",
                 "preprocessing.face.0.tile_grid");
  expect_refused(kMinimal + "preprocessing: {face: [{kind: sharpen}]}\n",
                 "preprocessing.face.0.kind");
  expect_refused(kMinimal + "alignment: {margin: 1.5}\n", "alignment.margin");
  expect_refused(kMinimal + "alignment: {output_size: 96}\n",
                 "SFace needs alignment.output_size 112");
  expect_refused(
      "schema_version: 1\nacquisition: {kind: webcam}\n"
      "detector: {kind: yunet, score_threshold: 1}\nembedder: {kind: sface}\n",
      "detector.score_threshold");
  expect_refused(
      "schema_version: 1\nacquisition: {kind: webcam}\n"
      "detector: {kind: yunet, top_k: many}\nembedder: {kind: sface}\n",
      "detector.top_k");
  expect_refused(
      "schema_version: 1\nacquisition: {kind: webcam}\ndetector: {kind: yunet}\n"
      "embedder: {kind: lbph}\n",
      "embedder.kind");
}

TEST(PipelineConfig, AMissingFileIsAConfigError) {
  EXPECT_THROW((void)vv::load_pipeline_config(kRepo / "config" / "missing.yaml"), vv::ConfigError);
}

TEST(ModelManifest, TheShippedManifestResolvesPinnedFiles) {
  const vv::ModelStore store =
      vv::load_model_store(kRepo / "config" / "models.yaml", kRepo / "data" / "models");
  const vv::ModelFile sface = store.file("sface_2021dec");
  EXPECT_EQ(sface.path, kRepo / "data" / "models" / "face_recognition_sface_2021dec.onnx");
  EXPECT_EQ(sface.sha256, "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79");
  EXPECT_EQ(sface.size, 38696353U);
  EXPECT_EQ(store.spec("yunet_2023mar").file, "face_detection_yunet_2023mar.onnx");
  EXPECT_THROW((void)store.file("unknown_model"), vv::ConfigError);
}

TEST(ModelManifest, MalformedManifestsAreRefused) {
  const std::string entry =
      "  - {id: a, file: a.onnx, sha256: " + std::string(64, 'a') +
      ", size: 3, url: 'https://example.invalid/a', license: MIT, source: x}\n";
  EXPECT_EQ(vv::parse_model_manifest("schema_version: 1\nmodels:\n" + entry, "m.yaml").size(), 1U);
  EXPECT_THROW(
      (void)vv::parse_model_manifest("schema_version: 1\nmodels:\n" + entry + entry, "m.yaml"),
      vv::ConfigError)
      << "duplicate ids";
  EXPECT_THROW(
      (void)vv::parse_model_manifest(
          "schema_version: 1\nmodels:\n  - {id: a, file: a.onnx, sha256: short, size: 3}\n",
          "m.yaml"),
      vv::ConfigError)
      << "a checksum that is not 64 hex digits";
  EXPECT_THROW(
      (void)vv::parse_model_manifest("schema_version: 1\nmodels:\n  - {id: a}\n", "m.yaml"),
      vv::ConfigError);
}

TEST(Factory, FileAndDirectorySourcesAreBuiltFromTheirConfig) {
  EXPECT_NE(dynamic_cast<vv::ImageFileSource*>(
                vv::build_frame_source(vv::ImageFileAcquisition{"face.png"}).get()),
            nullptr);
  EXPECT_NE(dynamic_cast<vv::DirectorySource*>(
                vv::build_frame_source(vv::DirectoryAcquisition{"frames", true}).get()),
            nullptr);
  EXPECT_NE(dynamic_cast<vv::WebcamSource*>(vv::build_frame_source(vv::WebcamOptions{}).get()),
            nullptr)
      << "building a webcam source does not open the camera";
}

TEST(Factory, TheModernProfileBuildsWithThePinnedModels) {
  const vv::ModelStore store =
      vv::load_model_store(kRepo / "config" / "models.yaml", kRepo / "data" / "models");
  if (!std::filesystem::exists(store.file("yunet_2023mar").path) ||
      !std::filesystem::exists(store.file("sface_2021dec").path)) {
    GTEST_SKIP() << "pinned models missing; run `uv run tasks.py fetch-models`";
  }
  vv::FacePipeline pipeline =
      vv::build_pipeline(vv::load_pipeline_config(kRepo / "config" / "pipeline.yaml"), store);
  EXPECT_EQ(pipeline.detector_id(), "yunet_2023mar");
  EXPECT_EQ(pipeline.model_id(), "sface_2021dec");
  EXPECT_EQ(pipeline.model_version(), "0ba9fbfa01b5") << "the first 12 hex digits, as in Python";
  const vv::FaceAnalysis analysis =
      pipeline.analyze(vv::new_frame(vv::testing::pattern(320, 240, 1), "file:pattern"));
  EXPECT_EQ(vv::face_count(analysis), 0U);
  EXPECT_FALSE(analysis.embedding.has_value());
}

}  // namespace
