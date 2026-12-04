// vaultgate-vision-embed: runs the C++ pipeline over image files for the parity check with the
// Python reference (scripts/vision_parity.py). An evaluation tool, never part of the service.
//
//   vaultgate-vision-embed [--config PATH] [--models-manifest PATH] [--models-dir PATH] < list
//
// Reads one image path per line on stdin and writes one JSON object per line on stdout:
// {"image", "faces", "box", "embedding"}, where `faces` is the face count analyze() sees and
// `box`/`embedding` belong to the subject embed_subject() picks (null without one), or
// {"image", "error"} when the file cannot be decoded.

#include <cstddef>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>  // IWYU pragma: keep
#include <nlohmann/json_fwd.hpp>
#include <opencv2/core/mat.hpp>

#include "vaultgate/vision/acquisition.hpp"
#include "vaultgate/vision/config.hpp"
#include "vaultgate/vision/face_pipeline.hpp"
#include "vaultgate/vision/pipeline.hpp"

namespace {

namespace vv = vaultgate::vision;

constexpr int kUsageError = 2;

struct Options {
  std::filesystem::path config = "config/pipeline.yaml";
  std::filesystem::path models_manifest = "config/models.yaml";
  std::filesystem::path models_dir = "data/models";
};

bool parse(std::span<char*> args, Options& options) {
  for (std::size_t i = 1; i + 1 < args.size(); i += 2) {
    const std::string_view flag = args[i];
    const std::filesystem::path value = std::string(args[i + 1]);
    if (flag == "--config") {
      options.config = value;
    } else if (flag == "--models-manifest") {
      options.models_manifest = value;
    } else if (flag == "--models-dir") {
      options.models_dir = value;
    } else {
      return false;
    }
  }
  return args.size() % 2 == 1;
}

nlohmann::json describe(const std::string& image, const vv::FacePipeline& pipeline) {
  // Paths arrive in UTF-8 whatever the platform's narrow encoding.
  const cv::Mat frame =
      vv::decode_image_file(std::filesystem::path(std::u8string(image.begin(), image.end())));
  const vv::FaceAnalysis analysis = pipeline.analyze(vv::new_frame(frame, "file:" + image));
  nlohmann::json line = {{"image", image},
                         {"faces", vv::face_count(analysis)},
                         {"box", nullptr},
                         {"embedding", nullptr}};
  if (const auto subject = pipeline.embed_subject(frame)) {
    const vv::Box& box = subject->second.box;
    line["box"] = {box.x, box.y, box.width, box.height};
    line["embedding"] = subject->first;
  }
  return line;
}

int run(std::span<char*> args) {
  Options options;
  if (!parse(args, options)) {
    std::cerr << "usage: vaultgate-vision-embed [--config PATH] [--models-manifest PATH] "
                 "[--models-dir PATH] < image-list\n";
    return kUsageError;
  }
  try {
    const vv::PipelineConfig config = vv::load_pipeline_config(options.config);
    const vv::FacePipeline pipeline = vv::build_pipeline(
        config, vv::load_model_store(options.models_manifest, options.models_dir));
    std::string image;
    while (std::getline(std::cin, image)) {
      if (!image.empty() && image.back() == '\r') {
        image.pop_back();
      }
      if (image.empty()) {
        continue;
      }
      try {
        std::cout << describe(image, pipeline).dump() << '\n';
      } catch (const vv::AcquisitionError& error) {
        std::cout << nlohmann::json{{"image", image}, {"error", error.what()}}.dump() << '\n';
      }
    }
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return kUsageError;
  }
  return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    return run(std::span<char*>(argv, static_cast<std::size_t>(argc)));
  } catch (...) {
    // Last resort: run() reports the errors it expects; nothing may escape main().
    return EXIT_FAILURE;
  }
}
