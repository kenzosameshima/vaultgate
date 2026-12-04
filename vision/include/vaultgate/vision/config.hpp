#pragma once

// Pipeline configuration (config/pipeline.yaml) and the pinned model manifest
// (config/models.yaml), ported from py/src/vaultgate/pipeline/config.py and model_store.py,
// and the factory that builds a FacePipeline and a FrameSource from them.
//
// Validation is as strict as the Python reference: unknown keys, wrong types and
// out-of-range values throw ConfigError naming the file and the offending field. The C++
// service implements the modern profile only (YuNet + SFace); the classic detectors and
// embedders (haar, lbph, eigenfaces) stay in the Python reference and are refused here.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/face_pipeline.hpp"
#include "vaultgate/vision/pipeline.hpp"
#include "vaultgate/vision/preprocessing.hpp"

namespace vaultgate::vision {

class ConfigError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct ImageFileAcquisition {
  std::filesystem::path path;
};

struct DirectoryAcquisition {
  std::filesystem::path path;
  bool loop = false;
};

using AcquisitionConfig = std::variant<WebcamOptions, ImageFileAcquisition, DirectoryAcquisition>;

struct YuNetConfig {
  std::string model = "yunet_2023mar";
  YuNetOptions options;
};

struct SFaceConfig {
  std::string model = "sface_2021dec";
};

struct PipelineConfig {
  AcquisitionConfig acquisition;
  std::vector<PreprocessingStep> frame_steps;  // preprocessing.frame
  std::vector<PreprocessingStep> face_steps;   // preprocessing.face
  YuNetConfig detector;
  AlignmentOptions alignment;
  SFaceConfig embedder;
};

// Parses YAML text; `origin` names the source in error messages.
[[nodiscard]] PipelineConfig parse_pipeline_config(const std::string& yaml,
                                                   const std::filesystem::path& origin);
[[nodiscard]] PipelineConfig load_pipeline_config(const std::filesystem::path& path);

// One entry of config/models.yaml.
struct ModelSpec {
  std::string id;
  std::string file;
  std::string sha256;
  std::uintmax_t size = 0;
};

// Resolves model ids to pinned files under a models directory (data/models).
class ModelStore {
 public:
  ModelStore(std::vector<ModelSpec> specs, std::filesystem::path models_dir);

  // Throws ConfigError for an unknown id.
  [[nodiscard]] const ModelSpec& spec(const std::string& id) const;
  [[nodiscard]] ModelFile file(const std::string& id) const;

 private:
  std::vector<ModelSpec> specs_;
  std::filesystem::path dir_;
};

[[nodiscard]] std::vector<ModelSpec> parse_model_manifest(const std::string& yaml,
                                                          const std::filesystem::path& origin);
[[nodiscard]] ModelStore load_model_store(const std::filesystem::path& manifest,
                                          const std::filesystem::path& models_dir);

// Builds the pipeline; model files are verified as they load (ModelError on mismatch).
[[nodiscard]] FacePipeline build_pipeline(const PipelineConfig& config, const ModelStore& models);
[[nodiscard]] std::unique_ptr<FrameSource> build_frame_source(const AcquisitionConfig& config);

}  // namespace vaultgate::vision
