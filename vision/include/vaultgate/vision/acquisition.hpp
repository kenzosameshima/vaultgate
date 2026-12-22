#pragma once

// Phase 1 (acquisition), ported from py/src/vaultgate/pipeline/acquisition.py: frames from a
// webcam, an image file or a directory. Every failure (missing device, unreadable file, empty
// directory) is thrown as AcquisitionError, which the service reports as UNAVAILABLE and the
// policy turns into a denial.

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace vaultgate::vision {

// One acquired 8-bit BGR image and where it came from.
struct Frame {
  cv::Mat image;
  std::string frame_id;  // 32 lowercase hex digits from 128 random bits
  std::chrono::system_clock::time_point captured_at;
  std::string source;  // "file:<name>" or "webcam:<index>"
};

class AcquisitionError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// A fresh frame stamped with a random id and the current time.
[[nodiscard]] Frame new_frame(cv::Mat image, std::string source);

// Decodes an image file as BGR; reads through std::filesystem, so non-ASCII paths work.
[[nodiscard]] cv::Mat decode_image_file(const std::filesystem::path& path);

// Produces frames; throws AcquisitionError when it cannot.
class FrameSource {
 public:
  FrameSource() = default;
  FrameSource(const FrameSource&) = delete;
  FrameSource& operator=(const FrameSource&) = delete;
  FrameSource(FrameSource&&) = delete;
  FrameSource& operator=(FrameSource&&) = delete;
  virtual ~FrameSource() = default;

  [[nodiscard]] virtual Frame read() = 0;
  // Drops frames captured before this call that read() would still return. Files are read on
  // demand, so by default nothing is buffered.
  virtual void discard_buffered() {}
  virtual void close() {}
};

// Returns the same image file on every read.
class ImageFileSource final : public FrameSource {
 public:
  explicit ImageFileSource(std::filesystem::path path);
  [[nodiscard]] Frame read() override;

 private:
  std::filesystem::path path_;
};

// File extensions a DirectorySource picks up, compared case-insensitively.
inline constexpr std::array<const char*, 7> kImageExtensions = {".bmp", ".jpeg", ".jpg", ".png",
                                                                ".tif", ".tiff", ".webp"};

// Returns the images of a directory in file-name order, optionally looping. The directory is
// listed on the first read.
class DirectorySource final : public FrameSource {
 public:
  explicit DirectorySource(std::filesystem::path path, bool loop = false);
  [[nodiscard]] Frame read() override;

 private:
  const std::vector<std::filesystem::path>& files();

  std::filesystem::path path_;
  bool loop_;
  std::optional<std::vector<std::filesystem::path>> files_;
  std::size_t next_ = 0;
};

// The subset of cv::VideoCapture a WebcamSource uses, so tests can inject a fake camera.
class Capture {
 public:
  Capture() = default;
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  Capture(Capture&&) = delete;
  Capture& operator=(Capture&&) = delete;
  virtual ~Capture() = default;

  [[nodiscard]] virtual bool is_opened() const = 0;
  virtual bool read(cv::Mat& image) = 0;
  virtual bool set(int property, double value) = 0;
  virtual void release() = 0;
};

// Opens camera `index` through OpenCV backend `api` (a cv::VideoCaptureAPIs value).
using CaptureFactory = std::function<std::unique_ptr<Capture>(int index, int api)>;

// The OpenCV capture backends of config/pipeline.yaml.
enum class CaptureBackend : std::uint8_t { kAuto, kDshow, kMsmf, kV4l2, kAvfoundation };

struct WebcamOptions {
  int index = 0;
  CaptureBackend backend = CaptureBackend::kAuto;
  std::optional<int> width;
  std::optional<int> height;
};

// Frames a camera driver may have queued before a request (V4L2 queues 4 through OpenCV). An
// assumption about the driver: a deeper queue would leave old frames behind.
inline constexpr int kBufferedFrames = 5;

// Grabs frames from a local camera, opened on first use and released by close().
class WebcamSource final : public FrameSource {
 public:
  explicit WebcamSource(const WebcamOptions& options = {}, CaptureFactory factory = {});
  ~WebcamSource() override;
  WebcamSource(const WebcamSource&) = delete;
  WebcamSource& operator=(const WebcamSource&) = delete;
  WebcamSource(WebcamSource&&) = delete;
  WebcamSource& operator=(WebcamSource&&) = delete;

  [[nodiscard]] Frame read() override;
  // OpenCV cannot tell how old a frame is, so kBufferedFrames frames are read and dropped.
  void discard_buffered() override;
  void close() override;

 private:
  Capture& open();

  WebcamOptions options_;
  CaptureFactory factory_;
  std::unique_ptr<Capture> capture_;
};

}  // namespace vaultgate::vision
