// Phase 1 frame sources: files and directories written to a temporary folder, and a
// webcam behind a fake capture (no real camera is ever opened by the tests).

#include "vaultgate/vision/acquisition.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include "support.hpp"

namespace vv = vaultgate::vision;
namespace fs = std::filesystem;
using vv::testing::pattern;

namespace {

// A fresh, empty directory removed when the test ends.
class TempDir {
 public:
  TempDir() {
    std::random_device device;
    path_ = fs::temp_directory_path() / ("vaultgate-acq-" + std::to_string(device()));
    fs::create_directories(path_);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  TempDir(TempDir&&) = delete;
  TempDir& operator=(TempDir&&) = delete;
  ~TempDir() {
    std::error_code ignored;
    fs::remove_all(path_, ignored);
  }
  [[nodiscard]] const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

// Writes a PNG through std::ofstream so non-ASCII names work on every platform.
void write_png(const fs::path& path, const cv::Mat& image) {
  std::vector<uchar> bytes;
  ASSERT_TRUE(cv::imencode(".png", image, bytes));
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
}

bool same(const cv::Mat& a, const cv::Mat& b) {
  return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0.0;
}

TEST(Acquisition, NewFramesGetARandomHexIdAndTheCurrentTime) {
  const auto before = std::chrono::system_clock::now();
  const vv::Frame a = vv::new_frame(pattern(4, 4, 1), "file:a.png");
  const vv::Frame b = vv::new_frame(pattern(4, 4, 1), "file:a.png");
  const auto after = std::chrono::system_clock::now();
  EXPECT_EQ(a.frame_id.size(), 32U);
  EXPECT_EQ(a.frame_id.find_first_not_of("0123456789abcdef"), std::string::npos);
  EXPECT_NE(a.frame_id, b.frame_id);
  EXPECT_GE(a.captured_at, before);
  EXPECT_LE(a.captured_at, after);
  EXPECT_EQ(a.source, "file:a.png");
}

TEST(Acquisition, AnImageFileIsReturnedOnEveryRead) {
  const TempDir dir;
  const fs::path file = dir.path() / u8"rosto-\u00e7\u00e3o.png";
  const cv::Mat image = pattern(40, 30, 3);
  write_png(file, image);
  vv::ImageFileSource source(file);
  for (int i = 0; i < 2; ++i) {
    const vv::Frame frame = source.read();
    EXPECT_TRUE(same(frame.image, image));
    EXPECT_EQ(frame.source, "file:rosto-\xC3\xA7\xC3\xA3o.png") << "UTF-8 file name";
  }
}

TEST(Acquisition, AMissingOrUndecodableFileIsAnAcquisitionError) {
  const TempDir dir;
  EXPECT_THROW((void)vv::ImageFileSource(dir.path() / "missing.png").read(), vv::AcquisitionError);
  const fs::path junk = dir.path() / "junk.png";
  std::ofstream(junk) << "not an image";
  EXPECT_THROW((void)vv::ImageFileSource(junk).read(), vv::AcquisitionError);
  const fs::path empty = dir.path() / "empty.png";
  std::ofstream{empty};
  EXPECT_THROW((void)vv::decode_image_file(empty), vv::AcquisitionError);
}

TEST(Acquisition, ADirectoryYieldsItsImagesInNameOrderThenStops) {
  const TempDir dir;
  write_png(dir.path() / "b.png", pattern(8, 8, 2));
  write_png(dir.path() / "a.PNG", pattern(8, 8, 1));
  write_png(dir.path() / "c.png", pattern(8, 8, 3));
  std::ofstream(dir.path() / "notes.txt") << "ignored";
  vv::DirectorySource source(dir.path());
  EXPECT_EQ(source.read().source, "file:a.PNG");
  EXPECT_EQ(source.read().source, "file:b.png");
  const vv::Frame last = source.read();
  EXPECT_EQ(last.source, "file:c.png");
  EXPECT_TRUE(same(last.image, pattern(8, 8, 3)));
  EXPECT_THROW((void)source.read(), vv::AcquisitionError);
}

TEST(Acquisition, ALoopingDirectoryStartsOver) {
  const TempDir dir;
  write_png(dir.path() / "a.png", pattern(8, 8, 1));
  write_png(dir.path() / "b.png", pattern(8, 8, 2));
  vv::DirectorySource source(dir.path(), /*loop=*/true);
  std::vector<std::string> seen;
  for (int i = 0; i < 5; ++i) {
    seen.push_back(source.read().source);
  }
  EXPECT_EQ(seen, (std::vector<std::string>{"file:a.png", "file:b.png", "file:a.png", "file:b.png",
                                            "file:a.png"}));
}

TEST(Acquisition, AnEmptyOrMissingDirectoryIsAnAcquisitionError) {
  const TempDir dir;
  EXPECT_THROW((void)vv::DirectorySource(dir.path()).read(), vv::AcquisitionError);
  EXPECT_THROW((void)vv::DirectorySource(dir.path() / "missing").read(), vv::AcquisitionError);
}

// What the fake camera saw, shared with the test after the source owns the capture.
struct CameraLog {
  int opened_index = -1;
  int opened_api = -1;
  std::vector<std::pair<int, double>> settings;
  int releases = 0;
};

class FakeCapture final : public vv::Capture {
 public:
  FakeCapture(std::shared_ptr<CameraLog> log, bool opened, std::vector<cv::Mat> frames)
      : log_(std::move(log)), opened_(opened), frames_(std::move(frames)) {}
  [[nodiscard]] bool is_opened() const override { return opened_; }
  bool read(cv::Mat& image) override {
    if (next_ >= frames_.size()) {
      return false;
    }
    image = frames_[next_++];
    return true;
  }
  bool set(int property, double value) override {
    log_->settings.emplace_back(property, value);
    return true;
  }
  void release() override { ++log_->releases; }

 private:
  std::shared_ptr<CameraLog> log_;
  bool opened_;
  std::vector<cv::Mat> frames_;
  std::size_t next_ = 0;
};

vv::CaptureFactory fake_camera(const std::shared_ptr<CameraLog>& log, bool opened,
                               std::vector<cv::Mat> frames) {
  return [log, opened, frames](int index, int api) {
    log->opened_index = index;
    log->opened_api = api;
    return std::make_unique<FakeCapture>(log, opened, frames);
  };
}

TEST(Acquisition, AWebcamIsOpenedOnFirstReadWithItsBackendAndSize) {
  auto log = std::make_shared<CameraLog>();
  vv::WebcamSource source(
      {.index = 2, .backend = vv::CaptureBackend::kMsmf, .width = 640, .height = 480},
      fake_camera(log, true, {pattern(16, 12, 1), pattern(16, 12, 2)}));
  EXPECT_EQ(log->opened_index, -1) << "opened before the first read";
  const vv::Frame frame = source.read();
  EXPECT_EQ(log->opened_index, 2);
  EXPECT_EQ(log->opened_api, cv::CAP_MSMF);
  EXPECT_EQ(log->settings, (std::vector<std::pair<int, double>>{{cv::CAP_PROP_FRAME_WIDTH, 640},
                                                                {cv::CAP_PROP_FRAME_HEIGHT, 480}}));
  EXPECT_EQ(frame.source, "webcam:2");
  EXPECT_TRUE(same(frame.image, pattern(16, 12, 1)));
  EXPECT_TRUE(same(source.read().image, pattern(16, 12, 2)));
  source.close();
  EXPECT_EQ(log->releases, 1);
}

TEST(Acquisition, ACameraThatWillNotOpenOrReturnsNothingIsAnAcquisitionError) {
  auto closed = std::make_shared<CameraLog>();
  vv::WebcamSource refused({}, fake_camera(closed, false, {}));
  EXPECT_THROW((void)refused.read(), vv::AcquisitionError);
  EXPECT_EQ(closed->releases, 1) << "a capture that failed to open is released";
  EXPECT_EQ(closed->opened_api, cv::CAP_ANY);

  auto silent = std::make_shared<CameraLog>();
  vv::WebcamSource empty({}, fake_camera(silent, true, {}));
  EXPECT_THROW((void)empty.read(), vv::AcquisitionError);
}

TEST(Acquisition, DiscardingTheCameraBufferLeavesOnlyLaterFrames) {
  // With a driver that queues at most kBufferedFrames frames, the next one is new.
  std::vector<cv::Mat> frames;
  for (int n = 0; n < vv::kBufferedFrames; ++n) {
    frames.push_back(pattern(16, 12, n));
  }
  frames.push_back(pattern(16, 12, 100));
  vv::WebcamSource source({}, fake_camera(std::make_shared<CameraLog>(), true, frames));
  source.discard_buffered();
  EXPECT_TRUE(same(source.read().image, pattern(16, 12, 100)));

  vv::WebcamSource silent({}, fake_camera(std::make_shared<CameraLog>(), true, {}));
  EXPECT_THROW(silent.discard_buffered(), vv::AcquisitionError);
}

TEST(Acquisition, DiscardingDoesNotConsumeTheImagesOfADirectory) {
  const TempDir dir;
  write_png(dir.path() / "a.png", pattern(8, 8, 1));
  vv::DirectorySource source(dir.path());
  source.discard_buffered();
  EXPECT_EQ(source.read().source, "file:a.png");
}

TEST(Acquisition, AWebcamIsReleasedWhenTheSourceIsDestroyed) {
  auto log = std::make_shared<CameraLog>();
  {
    vv::WebcamSource source({}, fake_camera(log, true, {pattern(4, 4, 1)}));
    (void)source.read();
  }
  EXPECT_EQ(log->releases, 1);
}

}  // namespace
