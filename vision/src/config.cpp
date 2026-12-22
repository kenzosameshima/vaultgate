// Configuration loading and the pipeline factory; see config.py, model_store.py and
// factory.py. yaml-cpp parses; the Field helpers below validate as strictly as Pydantic's
// StrictModel: unknown keys, wrong types and out-of-range values name the offending field.

#include "vaultgate/vision/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <yaml-cpp/yaml.h>

#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/face_pipeline.hpp"
#include "vaultgate/vision/pipeline.hpp"
#include "vaultgate/vision/preprocessing.hpp"

namespace vaultgate::vision {
namespace {

constexpr int kSFaceInput = 112;
constexpr std::size_t kSha256HexDigits = 64;
constexpr std::size_t kVersionDigits = 12;

// A YAML node and its dotted location, for error messages.
class Field {
 public:
  Field(const YAML::Node& node, std::string location, const std::filesystem::path& origin)
      : node_(node), location_(std::move(location)), origin_(&origin) {}
  // YAML::Node has no non-throwing move, so neither does a Field.
  Field(const Field&) = default;
  Field(Field&&) noexcept(false) = default;
  Field& operator=(const Field&) = delete;
  Field& operator=(Field&&) = delete;
  ~Field() = default;

  [[noreturn]] void fail(const std::string& message) const {
    throw ConfigError(origin_->string() + ": " + (location_.empty() ? "<root>" : location_) + ": " +
                      message);
  }

  [[nodiscard]] const YAML::Node& node() const { return node_; }
  [[nodiscard]] bool present() const { return node_.IsDefined() && !node_.IsNull(); }

  // A mapping whose keys are all in `allowed`.
  void expect_mapping(std::initializer_list<const char*> allowed) const {
    if (!node_.IsMap()) {
      fail("expected a mapping");
    }
    for (const auto& item : node_) {
      const auto key = item.first.as<std::string>();
      if (std::ranges::none_of(allowed, [&key](const char* k) { return key == k; })) {
        child(key).fail("unknown key");
      }
    }
  }

  [[nodiscard]] Field child(const std::string& key) const {
    // Lookups go through a const node: yaml-cpp's non-const operator[] may insert the key.
    const YAML::Node& node = node_;
    return {node[key], location_.empty() ? key : location_ + "." + key, *origin_};
  }

  [[nodiscard]] Field required(const std::string& key) const {
    Field field = child(key);
    if (!field.present()) {
      field.fail("field required");
    }
    return field;
  }

  [[nodiscard]] std::vector<Field> items() const {
    if (!present()) {
      return {};
    }
    if (!node_.IsSequence()) {
      fail("expected a list");
    }
    std::vector<Field> out;
    out.reserve(node_.size());
    for (std::size_t i = 0; i < node_.size(); ++i) {
      out.emplace_back(node_[i], location_ + "." + std::to_string(i), *origin_);
    }
    return out;
  }

  template <typename T>
  [[nodiscard]] T scalar(const char* what) const {
    if (!node_.IsScalar()) {
      fail(std::string("expected ") + what);
    }
    try {
      return node_.as<T>();
    } catch (const YAML::BadConversion&) {
      fail(std::string("expected ") + what);
    }
  }

  [[nodiscard]] std::string text() const { return scalar<std::string>("a string"); }

  [[nodiscard]] bool boolean() const { return scalar<bool>("true or false"); }

  [[nodiscard]] long long integer(long long min, long long max) const {
    const auto value = scalar<long long>("an integer");
    if (value < min || value > max) {
      fail("must be between " + std::to_string(min) + " and " + std::to_string(max));
    }
    return value;
  }

  // A finite number in (low, high) or [low, high] depending on the flags.
  [[nodiscard]] double number(double low, bool low_inclusive, double high,
                              bool high_inclusive) const {
    const auto value = scalar<double>("a number");
    const bool above = low_inclusive ? value >= low : value > low;
    const bool below = high_inclusive ? value <= high : value < high;
    if (!std::isfinite(value) || !above || !below) {
      std::ostringstream range;
      range << "must be in " << (low_inclusive ? "[" : "(") << low << ", " << high
            << (high_inclusive ? "]" : ")");
      fail(range.str());
    }
    return value;
  }

  // One of `choices`; returns its index.
  [[nodiscard]] std::size_t choice(std::initializer_list<const char*> choices) const {
    const std::string value = text();
    std::size_t index = 0;
    for (const char* option : choices) {
      if (value == option) {
        return index;
      }
      ++index;
    }
    std::string list;
    for (const char* option : choices) {
      list += (list.empty() ? "" : ", ") + std::string(option);
    }
    fail("'" + value + "' is not one of: " + list);
  }

 private:
  YAML::Node node_;
  std::string location_;
  const std::filesystem::path* origin_;
};

int to_int(long long value) { return static_cast<int>(value); }

YAML::Node parse_yaml(const std::string& yaml, const std::filesystem::path& origin) {
  YAML::Node root;
  try {
    root = YAML::Load(yaml);
  } catch (const YAML::Exception& error) {
    throw ConfigError(origin.string() + ": invalid YAML: " + error.what());
  }
  if (!root.IsMap()) {
    throw ConfigError(origin.string() + ": expected a mapping at the top level");
  }
  return root;
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw ConfigError("cannot read " + path.string());
  }
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void check_schema_version(const Field& root) {
  if (root.required("schema_version").integer(1, 1) != 1) {
    root.child("schema_version").fail("must be 1");
  }
}

// --- phase 1: acquisition ---------------------------------------------------------------

AcquisitionConfig acquisition_of(const Field& field) {
  if (!field.node().IsMap()) {
    field.fail("expected a mapping");
  }
  switch (field.required("kind").choice({"webcam", "file", "directory"})) {
    case 0: {
      field.expect_mapping({"kind", "index", "backend", "width", "height"});
      WebcamOptions options;
      if (field.child("index").present()) {
        options.index = to_int(field.child("index").integer(0, INT32_MAX));
      }
      if (field.child("backend").present()) {
        options.backend = static_cast<CaptureBackend>(
            field.child("backend").choice({"auto", "dshow", "msmf", "v4l2", "avfoundation"}));
      }
      if (field.child("width").present()) {
        options.width = to_int(field.child("width").integer(1, INT32_MAX));
      }
      if (field.child("height").present()) {
        options.height = to_int(field.child("height").integer(1, INT32_MAX));
      }
      return options;
    }
    case 1:
      field.expect_mapping({"kind", "path"});
      return ImageFileAcquisition{.path = field.required("path").text()};
    default: {
      field.expect_mapping({"kind", "path", "loop"});
      DirectoryAcquisition directory{.path = field.required("path").text(), .loop = false};
      if (field.child("loop").present()) {
        directory.loop = field.child("loop").boolean();
      }
      return directory;
    }
  }
}

// --- phase 2: preprocessing -------------------------------------------------------------

PreprocessingStep step_of(const Field& field) {
  if (!field.node().IsMap()) {
    field.fail("expected a mapping");
  }
  switch (field.required("kind").choice({"gamma", "denoise", "clahe"})) {
    case 0:
      field.expect_mapping({"kind", "gamma"});
      return GammaStep{.gamma = field.required("gamma").number(0, false, 5, true)};
    case 1: {
      field.expect_mapping({"kind", "method", "strength"});
      DenoiseStep step;
      if (field.child("method").present()) {
        step.method = field.child("method").choice({"bilateral", "nl_means"}) == 0
                          ? DenoiseStep::Method::kBilateral
                          : DenoiseStep::Method::kNlMeans;
      }
      if (field.child("strength").present()) {
        step.strength = field.child("strength").number(0, false, 50, true);
      }
      return step;
    }
    default: {
      field.expect_mapping({"kind", "clip_limit", "tile_grid"});
      ClaheStep step;
      if (field.child("clip_limit").present()) {
        step.clip_limit = field.child("clip_limit").number(0, false, 40, true);
      }
      if (field.child("tile_grid").present()) {
        step.tile_grid = to_int(field.child("tile_grid").integer(1, 32));
      }
      return step;
    }
  }
}

std::vector<PreprocessingStep> steps_of(const Field& field) {
  std::vector<PreprocessingStep> steps;
  for (const Field& item : field.items()) {
    steps.push_back(step_of(item));
  }
  return steps;
}

// --- phases 3 and 4: detector, alignment, embedder ----------------------------------------

YuNetConfig detector_of(const Field& field) {
  if (!field.node().IsMap()) {
    field.fail("expected a mapping");
  }
  const Field kind = field.required("kind");
  if (kind.text() != "yunet") {
    kind.fail("'" + kind.text() +
              "' is not supported by the C++ vision service (yunet only; the classic "
              "profile stays in the Python reference)");
  }
  field.expect_mapping({"kind", "model", "score_threshold", "nms_threshold", "top_k"});
  YuNetConfig config;
  if (field.child("model").present()) {
    config.model = field.child("model").text();
  }
  if (field.child("score_threshold").present()) {
    config.options.score_threshold =
        static_cast<float>(field.child("score_threshold").number(0, false, 1, false));
  }
  if (field.child("nms_threshold").present()) {
    config.options.nms_threshold =
        static_cast<float>(field.child("nms_threshold").number(0, false, 1, false));
  }
  if (field.child("top_k").present()) {
    config.options.top_k = to_int(field.child("top_k").integer(1, 5000));
  }
  return config;
}

AlignmentOptions alignment_of(const Field& field) {
  AlignmentOptions options;
  if (!field.present()) {
    return options;
  }
  field.expect_mapping({"output_size", "margin"});
  if (field.child("output_size").present()) {
    options.output_size = to_int(field.child("output_size").integer(32, 512));
  }
  if (field.child("margin").present()) {
    options.margin = field.child("margin").number(0, true, 1, true);
  }
  return options;
}

SFaceConfig embedder_of(const Field& field) {
  if (!field.node().IsMap()) {
    field.fail("expected a mapping");
  }
  const Field kind = field.required("kind");
  if (kind.text() != "sface") {
    kind.fail("'" + kind.text() +
              "' is not supported by the C++ vision service (sface only; the classic "
              "profile stays in the Python reference)");
  }
  field.expect_mapping({"kind", "model"});
  SFaceConfig config;
  if (field.child("model").present()) {
    config.model = field.child("model").text();
  }
  return config;
}

// --- models -----------------------------------------------------------------------------

bool matches(const std::string& text, bool (*allowed)(char)) {
  return !text.empty() && std::ranges::all_of(text, allowed);
}

bool id_char(char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'; }
bool file_char(char c) { return (c >= 'A' && c <= 'Z') || id_char(c) || c == '.' || c == '-'; }
bool hex_char(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }

ModelSpec spec_of(const Field& field) {
  field.expect_mapping({"id", "file", "url", "sha256", "size", "license", "source"});
  ModelSpec spec;
  spec.id = field.required("id").text();
  if (!matches(spec.id, id_char)) {
    field.child("id").fail("must match ^[a-z0-9_]+$");
  }
  spec.file = field.required("file").text();
  if (!matches(spec.file, file_char)) {
    field.child("file").fail("must be a plain file name");
  }
  if (!field.required("url").text().starts_with("https://")) {
    field.child("url").fail("must start with https://");
  }
  spec.sha256 = field.required("sha256").text();
  if (spec.sha256.size() != kSha256HexDigits || !matches(spec.sha256, hex_char)) {
    field.child("sha256").fail("must be 64 lowercase hex digits");
  }
  spec.size = static_cast<std::uintmax_t>(field.required("size").integer(1, INT64_MAX));
  if (field.required("license").text().empty()) {
    field.child("license").fail("must not be empty");
  }
  if (field.required("source").text().empty()) {
    field.child("source").fail("must not be empty");
  }
  return spec;
}

// YuNetDetector and SFaceEmbedder behind the pipeline's interfaces, with the ids the
// Python reference reports.
class YuNetPhase final : public Detector {
 public:
  YuNetPhase(const ModelFile& model, const YuNetConfig& config)
      : detector_(model, config.options), id_(config.model) {}
  std::vector<Detection> detect(const cv::Mat& frame) override { return detector_.detect(frame); }
  [[nodiscard]] std::string detector_id() const override { return id_; }
  [[nodiscard]] bool reports_landmarks() const override { return true; }

 private:
  YuNetDetector detector_;
  std::string id_;
};

class SFacePhase final : public Embedder {
 public:
  SFacePhase(const ModelFile& model, std::string id)
      : embedder_(model), id_(std::move(id)), version_(model.sha256.substr(0, kVersionDigits)) {}
  std::vector<float> embed(const FaceCrop& face) override { return embedder_.embed(face); }
  [[nodiscard]] std::string model_id() const override { return id_; }
  [[nodiscard]] std::string model_version() const override { return version_; }

 private:
  SFaceEmbedder embedder_;
  std::string id_;
  std::string version_;
};

}  // namespace

PipelineConfig parse_pipeline_config(const std::string& yaml, const std::filesystem::path& origin) {
  const Field root(parse_yaml(yaml, origin), "", origin);
  root.expect_mapping(
      {"schema_version", "acquisition", "preprocessing", "detector", "alignment", "embedder"});
  check_schema_version(root);
  PipelineConfig config{.acquisition = acquisition_of(root.required("acquisition")),
                        .frame_steps = {},
                        .face_steps = {},
                        .detector = detector_of(root.required("detector")),
                        .alignment = alignment_of(root.child("alignment")),
                        .embedder = embedder_of(root.required("embedder"))};
  const Field preprocessing = root.child("preprocessing");
  if (preprocessing.present()) {
    preprocessing.expect_mapping({"frame", "face"});
    config.frame_steps = steps_of(preprocessing.child("frame"));
    config.face_steps = steps_of(preprocessing.child("face"));
  }
  if (config.alignment.output_size != kSFaceInput) {
    root.child("alignment")
        .fail("SFace needs alignment.output_size 112, got " +
              std::to_string(config.alignment.output_size));
  }
  return config;
}

PipelineConfig load_pipeline_config(const std::filesystem::path& path) {
  return parse_pipeline_config(read_file(path), path);
}

ModelStore::ModelStore(std::vector<ModelSpec> specs, std::filesystem::path models_dir)
    : specs_(std::move(specs)), dir_(std::move(models_dir)) {}

const ModelSpec& ModelStore::spec(const std::string& id) const {
  const auto found = std::ranges::find(specs_, id, &ModelSpec::id);
  if (found == specs_.end()) {
    throw ConfigError("unknown model '" + id + "'");
  }
  return *found;
}

ModelFile ModelStore::file(const std::string& id) const {
  const ModelSpec& found = spec(id);
  return {.path = dir_ / found.file, .sha256 = found.sha256, .size = found.size};
}

std::vector<ModelSpec> parse_model_manifest(const std::string& yaml,
                                            const std::filesystem::path& origin) {
  const Field root(parse_yaml(yaml, origin), "", origin);
  root.expect_mapping({"schema_version", "models"});
  check_schema_version(root);
  std::vector<ModelSpec> specs;
  std::set<std::string> ids;
  std::set<std::string> files;
  for (const Field& item : root.required("models").items()) {
    ModelSpec spec = spec_of(item);
    if (!ids.insert(spec.id).second) {
      item.child("id").fail("duplicate model id " + spec.id);
    }
    if (!files.insert(spec.file).second) {
      item.child("file").fail("duplicate model file " + spec.file);
    }
    specs.push_back(std::move(spec));
  }
  return specs;
}

ModelStore load_model_store(const std::filesystem::path& manifest,
                            const std::filesystem::path& models_dir) {
  return {parse_model_manifest(read_file(manifest), manifest), models_dir};
}

FacePipeline build_pipeline(const PipelineConfig& config, const ModelStore& models) {
  return FacePipeline(FacePipelineParts{
      .detector = std::make_unique<YuNetPhase>(models.file(config.detector.model), config.detector),
      .embedder =
          std::make_unique<SFacePhase>(models.file(config.embedder.model), config.embedder.model),
      .aligner = FaceAligner(config.alignment),
      .frame_steps = PreprocessingChain(config.frame_steps),
      .face_steps = PreprocessingChain(config.face_steps),
      .liveness = nullptr});
}

std::unique_ptr<FrameSource> build_frame_source(const AcquisitionConfig& config) {
  if (const auto* webcam = std::get_if<WebcamOptions>(&config)) {
    return std::make_unique<WebcamSource>(*webcam);
  }
  if (const auto* file = std::get_if<ImageFileAcquisition>(&config)) {
    return std::make_unique<ImageFileSource>(file->path);
  }
  const auto& directory = std::get<DirectoryAcquisition>(config);
  return std::make_unique<DirectorySource>(directory.path, directory.loop);
}

}  // namespace vaultgate::vision
