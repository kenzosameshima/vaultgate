// Phase 1 frame sources; see acquisition.py.

#include "vaultgate/vision/acquisition.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace vaultgate::vision {
namespace {

constexpr int kIdWords = 4;  // 4 x 32 random bits
constexpr std::size_t kIdHexDigits = 32;

std::string random_hex_id() {
  static thread_local std::random_device device;
  constexpr std::array<char, 16> kDigits = {'0', '1', '2', '3', '4', '5', '6', '7',
                                            '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};
  std::string id;
  id.reserve(kIdHexDigits);
  for (int i = 0; i < kIdWords; ++i) {
    std::uint32_t word = device();
    for (int k = 0; k < 8; ++k) {
      id.push_back(kDigits.at(word & 0xFU));
      word >>= 4U;
    }
  }
  return id;
}

// A path's file name as UTF-8, whatever the platform's native encoding.
std::string utf8_name(const std::filesystem::path& path) {
  const std::u8string name = path.filename().u8string();
  return {name.begin(), name.end()};
}

std::string lower(std::string text) {
  std::ranges::transform(text, text.begin(),
                         [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return text;
}

bool is_image(const std::filesystem::path& path) {
  const std::string extension = lower(path.extension().string());
  return std::ranges::any_of(kImageExtensions,
                             [&extension](const char* known) { return extension == known; });
}

int capture_api(CaptureBackend backend) {
  switch (backend) {
    case CaptureBackend::kDshow:
      return cv::CAP_DSHOW;
    case CaptureBackend::kMsmf:
      return cv::CAP_MSMF;
    case CaptureBackend::kV4l2:
      return cv::CAP_V4L2;
    case CaptureBackend::kAvfoundation:
      return cv::CAP_AVFOUNDATION;
    case CaptureBackend::kAuto:
      break;
  }
  return cv::CAP_ANY;
}

// cv::VideoCapture behind the Capture interface.
class OpenCvCapture final : public Capture {
 public:
  OpenCvCapture(int index, int api) : capture_(index, api) {}
  [[nodiscard]] bool is_opened() const override { return capture_.isOpened(); }
  bool read(cv::Mat& image) override { return capture_.read(image); }
  bool set(int property, double value) override { return capture_.set(property, value); }
  void release() override { capture_.release(); }

 private:
  cv::VideoCapture capture_;
};

}  // namespace

Frame new_frame(cv::Mat image, std::string source) {
  return {.image = std::move(image),
          .frame_id = random_hex_id(),
          .captured_at = std::chrono::system_clock::now(),
          .source = std::move(source)};
}

cv::Mat decode_image_file(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw AcquisitionError("cannot read " + utf8_name(path));
  }
  const std::vector<uchar> data{std::istreambuf_iterator<char>(stream),
                                std::istreambuf_iterator<char>()};
  cv::Mat image;
  if (!data.empty()) {
    image = cv::imdecode(data, cv::IMREAD_COLOR);
  }
  if (image.empty()) {
    throw AcquisitionError("cannot decode " + utf8_name(path) + " as an image");
  }
  return image;
}

ImageFileSource::ImageFileSource(std::filesystem::path path) : path_(std::move(path)) {}

Frame ImageFileSource::read() {
  return new_frame(decode_image_file(path_), "file:" + utf8_name(path_));
}

DirectorySource::DirectorySource(std::filesystem::path path, bool loop)
    : path_(std::move(path)), loop_(loop) {}

const std::vector<std::filesystem::path>& DirectorySource::files() {
  if (!files_) {
    std::error_code error;
    if (!std::filesystem::is_directory(path_, error)) {
      throw AcquisitionError(utf8_name(path_) + " is not a directory");
    }
    std::vector<std::filesystem::path> found;
    for (const auto& entry : std::filesystem::directory_iterator(path_, error)) {
      if (entry.is_regular_file() && is_image(entry.path())) {
        found.push_back(entry.path());
      }
    }
    if (error) {
      throw AcquisitionError("cannot list " + utf8_name(path_) + ": " + error.message());
    }
    if (found.empty()) {
      throw AcquisitionError(utf8_name(path_) + " contains no images");
    }
    std::ranges::sort(found);
    files_ = std::move(found);
  }
  return *files_;
}

Frame DirectorySource::read() {
  const auto& all = files();
  if (next_ >= all.size()) {
    if (!loop_) {
      throw AcquisitionError("no more images in " + utf8_name(path_));
    }
    next_ = 0;
  }
  const std::filesystem::path& path = all[next_++];
  return new_frame(decode_image_file(path), "file:" + utf8_name(path));
}

WebcamSource::WebcamSource(const WebcamOptions& options, CaptureFactory factory)
    : options_(options), factory_(std::move(factory)) {
  if (!factory_) {
    factory_ = [](int index, int api) { return std::make_unique<OpenCvCapture>(index, api); };
  }
}

WebcamSource::~WebcamSource() { close(); }

Capture& WebcamSource::open() {
  if (!capture_) {
    std::unique_ptr<Capture> capture = factory_(options_.index, capture_api(options_.backend));
    if (!capture || !capture->is_opened()) {
      if (capture) {
        capture->release();
      }
      throw AcquisitionError("camera " + std::to_string(options_.index) + " could not be opened");
    }
    if (options_.width) {
      capture->set(cv::CAP_PROP_FRAME_WIDTH, *options_.width);
    }
    if (options_.height) {
      capture->set(cv::CAP_PROP_FRAME_HEIGHT, *options_.height);
    }
    capture_ = std::move(capture);
  }
  return *capture_;
}

Frame WebcamSource::read() {
  cv::Mat image;
  if (!open().read(image) || image.empty()) {
    throw AcquisitionError("camera " + std::to_string(options_.index) + " returned no frame");
  }
  return new_frame(image, "webcam:" + std::to_string(options_.index));
}

void WebcamSource::discard_buffered() {
  for (int i = 0; i < kBufferedFrames; ++i) {
    (void)read();
  }
}

void WebcamSource::close() {
  if (capture_) {
    capture_->release();
    capture_.reset();
  }
}

}  // namespace vaultgate::vision
