// vaultgate-vision: the VisionService over the C++ pipeline, as its own process.
//
//   vaultgate-vision [--config config/pipeline.yaml] [--models-manifest config/models.yaml]
//                    [--models-dir data/models] [--host 127.0.0.1] [--port 50051]
//
// Once listening it prints one JSON line on stdout, {"event": "listening", "address": "..."},
// as python -m vaultgate.vision_service does, so a supervisor or a test can learn the bound
// port. Errors before that are printed on stderr with exit status 2. There is no synthetic
// source: this binary only ever runs the real pipeline.

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

#include <nlohmann/json.hpp>  // IWYU pragma: keep
#include <nlohmann/json_fwd.hpp>

#include "vaultgate/vision/config.hpp"
#include "vaultgate/vision/service.hpp"
#include "vaultgate/vision/version.hpp"

namespace {

namespace vv = vaultgate::vision;

constexpr int kUsageError = 2;
constexpr int kMaxPort = 65535;
constexpr std::chrono::milliseconds kStopPoll{50};

const char* const kUsage =
    "usage: vaultgate-vision [--config PATH] [--models-manifest PATH] [--models-dir PATH]\n"
    "                        [--host LOOPBACK_IP] [--port PORT]\n";

struct Options {
  std::filesystem::path config = "config/pipeline.yaml";
  std::filesystem::path models_manifest = "config/models.yaml";
  std::filesystem::path models_dir = "data/models";
  std::string host = "127.0.0.1";
  std::uint16_t port = 50051;
};

class UsageError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

std::uint16_t parse_port(const std::string& text) {
  std::size_t used = 0;
  int value = -1;
  try {
    value = std::stoi(text, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used != text.size() || value < 0 || value > kMaxPort) {
    throw UsageError("--port must be a number from 0 to 65535");
  }
  return static_cast<std::uint16_t>(value);
}

Options parse(std::span<char*> args) {
  Options options;
  for (std::size_t i = 1; i < args.size(); ++i) {
    const std::string_view flag = args[i];
    if (flag == "--help" || flag == "-h") {
      std::cout << kUsage;
      std::exit(0);  // NOLINT(concurrency-mt-unsafe): single-threaded at this point
    }
    if (i + 1 >= args.size()) {
      throw UsageError(std::string(flag) + " needs a value");
    }
    const std::string value = args[++i];
    if (flag == "--config") {
      options.config = value;
    } else if (flag == "--models-manifest") {
      options.models_manifest = value;
    } else if (flag == "--models-dir") {
      options.models_dir = value;
    } else if (flag == "--host") {
      options.host = value;
    } else if (flag == "--port") {
      options.port = parse_port(value);
    } else {
      throw UsageError("unknown option " + std::string(flag));
    }
  }
  return options;
}

// One JSON line on stderr, the log format of the Python service.
void log(const std::string& level, const std::string& message, const nlohmann::json& extra = {}) {
  nlohmann::json line = {{"level", level}, {"logger", "vaultgate.vision"}, {"message", message}};
  if (extra.is_object()) {
    line.update(extra);
  }
  std::cerr << line.dump() << '\n' << std::flush;
}

std::atomic<bool> g_stop{false};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
static_assert(std::atomic<bool>::is_always_lock_free, "written by a signal handler");

// Only records the request. The signal may arrive on one of gRPC's own threads, and stopping the
// server waits for all of them, so from here it could wait for itself forever. A second signal
// falls back to the default handler.
extern "C" void on_signal(int /*signal*/) {
  (void)std::signal(SIGINT, SIG_DFL);
  (void)std::signal(SIGTERM, SIG_DFL);
  g_stop = true;
}

int run(std::span<char*> args) {
  Options options;
  try {
    options = parse(args);
  } catch (const UsageError& error) {
    std::cerr << "error: " << error.what() << '\n' << kUsage;
    return kUsageError;
  }

  std::unique_ptr<vv::PipelineEvidenceSource> source;
  std::unique_ptr<vv::VisionServer> server;
  try {
    const vv::PipelineConfig config = vv::load_pipeline_config(options.config);
    const vv::ModelStore models = vv::load_model_store(options.models_manifest, options.models_dir);
    source = std::make_unique<vv::PipelineEvidenceSource>(
        vv::build_frame_source(config.acquisition), vv::build_pipeline(config, models));
    const vv::SourceInfo info = source->describe();
    log("INFO", "pipeline ready",
        {{"detector_id", info.detector_id},
         {"model_id", info.model_id},
         {"version", std::string(vv::version())}});
    server = vv::VisionServer::start(*source, options.host, options.port);
  } catch (const vv::LoopbackRequiredError& error) {
    std::cerr << "error: the vision service listens on loopback only: " << error.what() << '\n';
    return kUsageError;
  } catch (const std::exception& error) {
    // Config, model and listen errors: nothing is served.
    std::cerr << "error: cannot start the vision service: " << error.what() << '\n';
    return kUsageError;
  }

  // Before anyone is told the address, so that whoever knows it can stop the service cleanly.
  (void)std::signal(SIGINT, on_signal);
  (void)std::signal(SIGTERM, on_signal);
  std::cout << nlohmann::json{{"event", "listening"}, {"address", server->address()}}.dump() << '\n'
            << std::flush;
  while (!g_stop) {
    std::this_thread::sleep_for(kStopPoll);
  }
  server->shutdown();
  log("INFO", "stopped");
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
