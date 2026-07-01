#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cctype>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <deque>
#include <unordered_map>
#include <cerrno>
#include <linux/input.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "ztu/cv.hpp"
#include <opencv2/freetype.hpp>
#include "ztu/nn/structures.hpp"
#include "ztu/nn/yolov5_ztopt_3out_postprocess.hpp"
#include "ztu/rk/ez_rknn.hpp"

namespace {
constexpr const char* kDriverPath = "/dev/pango_pci_driver";
constexpr int kImageWidth = 640;
constexpr int kImageHeight = 640;
constexpr int kLineBytes = kImageWidth * 2;  // RGB565
constexpr int kFrameBytes = kLineBytes * kImageHeight;
constexpr int kDmaPacketSize = 4096;
static const std::vector<std::string> kClasses = {
    "vehicle", "person", "license_plate", "red_light", "green_light"};
static const std::vector<cv::Scalar> kClassColors = {
    cv::Scalar(255, 140, 0),
    cv::Scalar(0, 215, 255),
    cv::Scalar(255, 0, 255),
    cv::Scalar(0, 0, 255),
    cv::Scalar(0, 255, 0)
};
constexpr int kClsVehicle = 0;
constexpr int kClsPerson = 1;
constexpr int kClsPlate = 2;
constexpr int kClsRed = 3;
constexpr int kClsGreen = 4;

#define TYPE 'S'
#define PCI_MAP_ADDR_CMD _IOWR(TYPE, 2, int)
#define PCI_DMA_WRITE_CMD _IOWR(TYPE, 5, int)
#define PCI_READ_FROM_KERNEL_CMD _IOWR(TYPE, 6, int)
#define PCI_UMAP_ADDR_CMD _IOWR(TYPE, 7, int)

struct DmaData {
  std::array<unsigned char, kDmaPacketSize> read_buf;
  std::array<unsigned char, kDmaPacketSize> write_buf;
};

struct DmaOperation {
  uint32_t current_len;
  uint32_t offset_addr;
  uint32_t cmd;
  DmaData data;
};

void rgb565_to_bgr(const uint8_t* src565, uint8_t* dstBgr, size_t pixels);

class SourceFps {
 public:
  void tick() {
    ++count_;
    auto now = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(now - last_).count();
    if (sec >= 1.0) {
      fps_.store(count_ / sec, std::memory_order_relaxed);
      count_ = 0;
      last_ = now;
    }
  }

  double value() const { return fps_.load(std::memory_order_relaxed); }

  void reset() {
    fps_.store(0.0, std::memory_order_relaxed);
    count_ = 0;
    last_ = std::chrono::steady_clock::now();
  }

 private:
  std::atomic<double> fps_{0.0};
  int count_{0};
  std::chrono::steady_clock::time_point last_{std::chrono::steady_clock::now()};
};

void busy_wait_us(int delay_us) {
  if (delay_us <= 0) {
    return;
  }
  auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(delay_us);
  while (std::chrono::steady_clock::now() < deadline) {
  }
}

class PcieGrabber {
 public:
  bool start(const char* driver_path, int line_gap_us) {
    stop();
    line_gap_us_ = std::max(0, line_gap_us);
    fd_ = open(driver_path, O_RDWR);
    if (fd_ < 0) {
      std::perror("open /dev/pango_pci_driver failed");
      return false;
    }

    dma_.current_len = kLineBytes / 4;
    dma_.offset_addr = 0;
    std::memset(dma_.data.write_buf.data(), 0, dma_.data.write_buf.size());
    std::memset(dma_.data.read_buf.data(), 0, dma_.data.read_buf.size());

    if (ioctl(fd_, PCI_MAP_ADDR_CMD, &dma_) < 0) {
      std::perror("ioctl PCI_MAP_ADDR_CMD failed");
      close(fd_);
      fd_ = -1;
      return false;
    }

    {
      std::lock_guard<std::mutex> lock(mtx_);
      latest_.release();
      frame_id_ = 0;
    }
    fps_.reset();
    running_.store(true);
    worker_ = std::thread([this]() { loop(); });
    return true;
  }

  bool getLatest(cv::Mat& out, uint64_t* frame_id = nullptr) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (latest_.empty()) {
      return false;
    }
    latest_.copyTo(out);
    if (frame_id) {
      *frame_id = frame_id_;
    }
    return true;
  }

  double fps() const { return fps_.value(); }

  bool isRunning() const { return running_.load(std::memory_order_relaxed); }

  void stop() {
    running_.store(false);
    if (worker_.joinable()) {
      worker_.join();
    }
    if (fd_ >= 0) {
      if (ioctl(fd_, PCI_UMAP_ADDR_CMD, &dma_) < 0) {
        std::perror("ioctl PCI_UMAP_ADDR_CMD failed");
      }
      close(fd_);
      fd_ = -1;
    }
  }

  ~PcieGrabber() { stop(); }

 private:
  void loop() {
    std::array<uint8_t, kFrameBytes> frame565{};
    std::array<uint8_t, kImageWidth * kImageHeight * 3> frameBgr{};
    int warmup_frames_remaining = 1;

    while (running_.load(std::memory_order_relaxed)) {
      bool ok = true;
      for (int i = 0; i < kImageHeight; ++i) {
        std::memset(dma_.data.read_buf.data(), 0, dma_.data.read_buf.size());
        if (ioctl(fd_, PCI_DMA_WRITE_CMD, &dma_) < 0) {
          std::perror("ioctl PCI_DMA_WRITE_CMD failed");
          ok = false;
          break;
        }
        if (line_gap_us_ > 0) {
          busy_wait_us(line_gap_us_);
        }
        if (ioctl(fd_, PCI_READ_FROM_KERNEL_CMD, &dma_) < 0) {
          std::perror("ioctl PCI_READ_FROM_KERNEL_CMD failed");
          ok = false;
          break;
        }
        std::memcpy(frame565.data() + i * kLineBytes, dma_.data.read_buf.data(), kLineBytes);
      }

      if (!ok) {
        running_.store(false, std::memory_order_relaxed);
        break;
      }

      if (warmup_frames_remaining > 0) {
        --warmup_frames_remaining;
        fps_.reset();
        std::cout << "[INFO] dropped first PCIe frame after start for sync warm-up" << std::endl;
        continue;
      }

      rgb565_to_bgr(frame565.data(), frameBgr.data(),
                    static_cast<size_t>(kImageWidth) * kImageHeight);
      cv::Mat frame(kImageHeight, kImageWidth, CV_8UC3, frameBgr.data());

      fps_.tick();
      {
        std::lock_guard<std::mutex> lock(mtx_);
        frame.copyTo(latest_);
        ++frame_id_;
      }
    }
  }

  int fd_{-1};
  int line_gap_us_{0};
  DmaOperation dma_{};
  std::atomic<bool> running_{false};
  std::thread worker_;
  mutable std::mutex mtx_;
  cv::Mat latest_;
  uint64_t frame_id_{0};
  SourceFps fps_;
};

class MediaGrabber {
 public:
  bool start(const std::string& url) {
    if (url.empty()) {
      return false;
    }
    stop();
    url_ = url;

    if (url_.rfind("rtsp://", 0) == 0) {
      setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS",
             "rtsp_transport;tcp|stimeout;2000000|max_delay;500000",
             1);
    }

    {
      std::lock_guard<std::mutex> lock(mtx_);
      latest_.release();
    }
    fps_.reset();
    running_.store(true);
    worker_ = std::thread([this]() { loop(); });
    return true;
  }

  bool getLatest(cv::Mat& out) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (latest_.empty()) {
      return false;
    }
    latest_.copyTo(out);
    return true;
  }

  double fps() const { return fps_.value(); }
  bool isRunning() const { return running_.load(std::memory_order_relaxed); }

  void stop() {
    running_.store(false);
    if (worker_.joinable()) {
      worker_.join();
    }
    if (cap_.isOpened()) {
      cap_.release();
    }
  }

  ~MediaGrabber() { stop(); }

 private:
  bool openCapture() {
    if (cap_.isOpened()) {
      cap_.release();
    }

    if (cap_.open(url_, cv::CAP_FFMPEG)) {
      cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);
      return true;
    }
    return false;
  }

  void loop() {
    cv::Mat frame;
    while (running_.load()) {
      if (!cap_.isOpened()) {
        if (!openCapture()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(500));
          continue;
        }
      }

      if (cap_.read(frame) && !frame.empty()) {
        fps_.tick();
        std::lock_guard<std::mutex> lock(mtx_);
        frame.copyTo(latest_);
      } else {
        cap_.release();
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
      }
    }
  }

  std::string url_;
  cv::VideoCapture cap_;
  std::atomic<bool> running_{false};
  std::thread worker_;
  std::mutex mtx_;
  cv::Mat latest_;
  SourceFps fps_;
};

class UsbCameraGrabber {
 public:
  bool start(const std::string& dev_path, int index, int width, int height, int fps) {
    if (index < 0) {
      return false;
    }
    stop();
    dev_path_ = dev_path;
    index_ = index;
    width_ = width;
    height_ = height;
    fps_req_ = fps;

    {
      std::lock_guard<std::mutex> lock(mtx_);
      latest_.release();
    }
    fps_.reset();
    running_.store(true, std::memory_order_relaxed);
    worker_ = std::thread([this]() { loop(); });
    return true;
  }

  bool getLatest(cv::Mat& out) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (latest_.empty()) {
      return false;
    }
    latest_.copyTo(out);
    return true;
  }

  double fps() const { return fps_.value(); }
  bool isRunning() const { return running_.load(std::memory_order_relaxed); }

  void stop() {
    running_.store(false, std::memory_order_relaxed);
    if (worker_.joinable()) {
      worker_.join();
    }
    if (cap_.isOpened()) {
      cap_.release();
    }
  }

  ~UsbCameraGrabber() { stop(); }

 private:
  bool openCapture() {
    if (cap_.isOpened()) {
      cap_.release();
    }

    bool ok = false;
    if (!dev_path_.empty()) {
      ok = cap_.open(dev_path_, cv::CAP_V4L2);
    }
    if (!ok) {
      ok = cap_.open(index_, cv::CAP_V4L2);
    }
    if (!ok) {
      return false;
    }

    if (width_ > 0) {
      cap_.set(cv::CAP_PROP_FRAME_WIDTH, static_cast<double>(width_));
    }
    if (height_ > 0) {
      cap_.set(cv::CAP_PROP_FRAME_HEIGHT, static_cast<double>(height_));
    }
    if (fps_req_ > 0) {
      cap_.set(cv::CAP_PROP_FPS, static_cast<double>(fps_req_));
    }
    cap_.set(cv::CAP_PROP_BUFFERSIZE, 1.0);
    return true;
  }

  void loop() {
    cv::Mat frame;
    while (running_.load(std::memory_order_relaxed)) {
      if (!cap_.isOpened()) {
        if (!openCapture()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(300));
          continue;
        }
      }

      if (cap_.read(frame) && !frame.empty()) {
        fps_.tick();
        std::lock_guard<std::mutex> lock(mtx_);
        frame.copyTo(latest_);
      } else {
        cap_.release();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    }
  }

  std::string dev_path_;
  int index_{0};
  int width_{640};
  int height_{640};
  int fps_req_{30};
  cv::VideoCapture cap_;
  std::atomic<bool> running_{false};
  std::thread worker_;
  std::mutex mtx_;
  cv::Mat latest_;
  SourceFps fps_;
};

class ButtonEventReader {
 public:
  bool start(const std::string& dev_path, int key_code, int debounce_ms) {
    stop();
    dev_path_ = dev_path;
    key_code_ = key_code;
    debounce_ms_ = std::max(50, debounce_ms);
    fd_ = open(dev_path_.c_str(), O_RDONLY | O_NONBLOCK);
    if (fd_ < 0) {
      return false;
    }
    last_toggle_tp_ = std::chrono::steady_clock::now() - std::chrono::milliseconds(debounce_ms_);
    return true;
  }

  bool pollToggle(int* key_code = nullptr) {
    if (fd_ < 0) {
      return false;
    }

    struct input_event ev {};
    bool toggled = false;
    while (true) {
      const ssize_t n = read(fd_, &ev, sizeof(ev));
      if (n == static_cast<ssize_t>(sizeof(ev))) {
        const bool key_match = (key_code_ <= 0) || (ev.code == key_code_);
        if (ev.type == EV_KEY && key_match && ev.value == 1) {
          auto now = std::chrono::steady_clock::now();
          const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_toggle_tp_).count();
          if (dt >= debounce_ms_) {
            toggled = true;
            last_toggle_tp_ = now;
            if (key_code) {
              *key_code = static_cast<int>(ev.code);
            }
          }
        }
        continue;
      }

      if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
        break;
      }
      break;
    }
    return toggled;
  }

  bool isReady() const { return fd_ >= 0; }

  const std::string& devPath() const { return dev_path_; }

  int keyCode() const { return key_code_; }

  void stop() {
    if (fd_ >= 0) {
      close(fd_);
      fd_ = -1;
    }
  }

  ~ButtonEventReader() { stop(); }

 private:
  int fd_{-1};
  int key_code_{115};
  int debounce_ms_{250};
  std::string dev_path_;
  std::chrono::steady_clock::time_point last_toggle_tp_{std::chrono::steady_clock::now()};
};

struct FlatDet {
  float x1{0.0F};
  float y1{0.0F};
  float x2{0.0F};
  float y2{0.0F};
  float score{0.0F};
  int cls{0};
};

struct PlateOcrResult {
  cv::Rect box;
  std::string text;
  std::string plate_color_zh;
  float det_score{0.0F};
};

struct ViolationEvent {
  int track_id{0};
  std::string name;
  cv::Rect box;
};

struct RuleTrack {
  int track_id{0};
  cv::Rect box;
  float conf{0.0F};
  int age_missed{0};
  std::deque<cv::Point2f> history;
  bool red_light_running{false};
  bool wrong_way{false};
};

class TrafficViolationEngine {
 public:
  struct Config {
    bool enabled{true};
    bool red_enabled{true};
    bool wrong_way_enabled{true};
    float track_iou_thresh{0.20F};
    int track_max_age{8};
    float track_min_conf{0.20F};
    int track_history_max{24};

    std::array<float, 4> stop_line{0.0F, 0.58F, 1.0F, 0.64F};
    std::array<float, 4> intersection_roi{0.0F, 0.40F, 1.0F, 0.98F};
    bool move_direction_down{true};  // true=top->down, false=bottom->up

    std::array<float, 2> wrong_way_allowed_direction{0.0F, -1.0F};
    float wrong_way_movement_threshold{30.0F};
    float wrong_way_min_cosine{-0.3F};
  };

  explicit TrafficViolationEngine(const Config& cfg) : cfg_(cfg) {}

  static bool parseNormRect(const std::string& s, std::array<float, 4>* out) {
    if (!out) {
      return false;
    }
    float x1 = 0.0F;
    float y1 = 0.0F;
    float x2 = 0.0F;
    float y2 = 0.0F;
    if (std::sscanf(s.c_str(), "%f,%f,%f,%f", &x1, &y1, &x2, &y2) != 4) {
      return false;
    }
    (*out)[0] = clamp01(std::min(x1, x2));
    (*out)[1] = clamp01(std::min(y1, y2));
    (*out)[2] = clamp01(std::max(x1, x2));
    (*out)[3] = clamp01(std::max(y1, y2));
    return true;
  }

  static bool parseVec2(const std::string& s, std::array<float, 2>* out) {
    if (!out) {
      return false;
    }
    float x = 0.0F;
    float y = 0.0F;
    if (std::sscanf(s.c_str(), "%f,%f", &x, &y) != 2) {
      return false;
    }
    (*out)[0] = x;
    (*out)[1] = y;
    return true;
  }

  void setConfig(const Config& cfg) { cfg_ = cfg; }

  const std::string& signalState() const { return signal_state_; }

  std::vector<ViolationEvent> update(const ztu::nn::object_detect_result_list& detections,
                                     int frame_w,
                                     int frame_h) {
    signal_state_ = detectSignalState(detections);
    std::vector<VehicleDet> vehicles = collectVehicleDetections(detections, frame_w, frame_h);
    updateTracks(vehicles);
    return detectViolations(frame_w, frame_h);
  }

 private:
  struct VehicleDet {
    cv::Rect box;
    float conf{0.0F};
  };

  static float clamp01(float v) {
    return std::max(0.0F, std::min(1.0F, v));
  }

  static cv::Point2f centerOf(const cv::Rect& r) {
    return cv::Point2f(static_cast<float>(r.x + r.width * 0.5F),
                       static_cast<float>(r.y + r.height * 0.5F));
  }

  static float iouRect(const cv::Rect& a, const cv::Rect& b) {
    const int x1 = std::max(a.x, b.x);
    const int y1 = std::max(a.y, b.y);
    const int x2 = std::min(a.x + a.width, b.x + b.width);
    const int y2 = std::min(a.y + a.height, b.y + b.height);
    const int w = std::max(0, x2 - x1);
    const int h = std::max(0, y2 - y1);
    const float inter = static_cast<float>(w * h);
    if (inter <= 0.0F) {
      return 0.0F;
    }
    const float area_a = static_cast<float>(std::max(0, a.width) * std::max(0, a.height));
    const float area_b = static_cast<float>(std::max(0, b.width) * std::max(0, b.height));
    const float uni = area_a + area_b - inter;
    return uni <= 1e-6F ? 0.0F : (inter / uni);
  }

  static float cosineSimilarity(const cv::Point2f& a, const cv::Point2f& b) {
    const float na = std::sqrt(a.x * a.x + a.y * a.y);
    const float nb = std::sqrt(b.x * b.x + b.y * b.y);
    if (na <= 1e-6F || nb <= 1e-6F) {
      return 1.0F;
    }
    return (a.x * b.x + a.y * b.y) / (na * nb);
  }

  bool pointInNormRect(float x, float y, const std::array<float, 4>& rect, int w, int h) const {
    const float x1 = rect[0] * static_cast<float>(w);
    const float y1 = rect[1] * static_cast<float>(h);
    const float x2 = rect[2] * static_cast<float>(w);
    const float y2 = rect[3] * static_cast<float>(h);
    return (x >= x1 && x <= x2 && y >= y1 && y <= y2);
  }

  bool crossesStopLine(float prev_y, float curr_y, int h) const {
    const float line_y = ((cfg_.stop_line[1] + cfg_.stop_line[3]) * 0.5F) * static_cast<float>(h);
    if (cfg_.move_direction_down) {
      return (prev_y < line_y && curr_y >= line_y);
    }
    return (prev_y > line_y && curr_y <= line_y);
  }

  std::string detectSignalState(const ztu::nn::object_detect_result_list& detections) const {
    float max_red = 0.0F;
    float max_green = 0.0F;
    for (const auto& d : detections.results) {
      if (d.cls_id == kClsRed) {
        max_red = std::max(max_red, d.prop);
      } else if (d.cls_id == kClsGreen) {
        max_green = std::max(max_green, d.prop);
      }
    }
    if (max_red >= max_green && max_red > 0.0F) {
      return "red";
    }
    if (max_green > 0.0F) {
      return "green";
    }
    return "unknown";
  }

  std::vector<VehicleDet> collectVehicleDetections(const ztu::nn::object_detect_result_list& detections,
                                                   int frame_w,
                                                   int frame_h) const {
    std::vector<VehicleDet> out;
    out.reserve(32);
    for (const auto& d : detections.results) {
      if (d.cls_id != kClsVehicle || d.prop < cfg_.track_min_conf) {
        continue;
      }
      int x1 = std::max(0, std::min(d.box.left, frame_w - 1));
      int y1 = std::max(0, std::min(d.box.top, frame_h - 1));
      int x2 = std::max(0, std::min(d.box.right, frame_w));
      int y2 = std::max(0, std::min(d.box.bottom, frame_h));
      if (x2 <= x1 || y2 <= y1) {
        continue;
      }
      VehicleDet vd;
      vd.box = cv::Rect(x1, y1, x2 - x1, y2 - y1);
      vd.conf = d.prop;
      out.push_back(std::move(vd));
    }
    return out;
  }

  void updateTracks(const std::vector<VehicleDet>& vehicles) {
    std::vector<int> track_ids;
    track_ids.reserve(tracks_.size());
    for (const auto& kv : tracks_) {
      track_ids.push_back(kv.first);
    }
    std::sort(track_ids.begin(), track_ids.end());

    std::vector<bool> used(vehicles.size(), false);
    for (int tid : track_ids) {
      auto it = tracks_.find(tid);
      if (it == tracks_.end()) {
        continue;
      }
      RuleTrack& tr = it->second;
      float best_iou = 0.0F;
      int best_idx = -1;
      for (size_t i = 0; i < vehicles.size(); ++i) {
        if (used[i]) {
          continue;
        }
        float iou = iouRect(tr.box, vehicles[i].box);
        if (iou > best_iou) {
          best_iou = iou;
          best_idx = static_cast<int>(i);
        }
      }
      if (best_idx >= 0 && best_iou >= cfg_.track_iou_thresh) {
        tr.box = vehicles[static_cast<size_t>(best_idx)].box;
        tr.conf = vehicles[static_cast<size_t>(best_idx)].conf;
        tr.age_missed = 0;
        tr.history.push_back(centerOf(tr.box));
        while (static_cast<int>(tr.history.size()) > cfg_.track_history_max) {
          tr.history.pop_front();
        }
        used[static_cast<size_t>(best_idx)] = true;
      } else {
        tr.age_missed += 1;
      }
    }

    for (size_t i = 0; i < vehicles.size(); ++i) {
      if (used[i]) {
        continue;
      }
      RuleTrack tr;
      tr.track_id = next_track_id_++;
      tr.box = vehicles[i].box;
      tr.conf = vehicles[i].conf;
      tr.history.push_back(centerOf(tr.box));
      tracks_.emplace(tr.track_id, std::move(tr));
    }

    std::vector<int> stale_ids;
    stale_ids.reserve(tracks_.size());
    for (const auto& kv : tracks_) {
      if (kv.second.age_missed > cfg_.track_max_age) {
        stale_ids.push_back(kv.first);
      }
    }
    for (int id : stale_ids) {
      tracks_.erase(id);
    }
  }

  std::vector<ViolationEvent> detectViolations(int frame_w, int frame_h) {
    std::vector<ViolationEvent> events;
    if (!cfg_.enabled) {
      return events;
    }
    for (auto& kv : tracks_) {
      RuleTrack& tr = kv.second;
      if (tr.history.size() < 2) {
        continue;
      }
      const cv::Point2f prev = tr.history[tr.history.size() - 2];
      const cv::Point2f curr = tr.history.back();
      const cv::Point2f step(curr.x - prev.x, curr.y - prev.y);
      const float step_dist = std::sqrt(step.x * step.x + step.y * step.y);

      if (cfg_.red_enabled && !tr.red_light_running && signal_state_ == "red") {
        // Simplified rule: red light + vehicle movement => red light violation.
        if (step_dist > 0.0F) {
          tr.red_light_running = true;
          events.push_back({tr.track_id, "red_light_running", tr.box});
        }
      }

      if (cfg_.wrong_way_enabled && !tr.wrong_way && tr.history.size() >= 3) {
        const cv::Point2f start = tr.history.front();
        const cv::Point2f end = tr.history.back();
        const cv::Point2f move(end.x - start.x, end.y - start.y);
        const float dist = std::sqrt(move.x * move.x + move.y * move.y);
        if (dist >= cfg_.wrong_way_movement_threshold) {
          const cv::Point2f allowed(cfg_.wrong_way_allowed_direction[0],
                                    cfg_.wrong_way_allowed_direction[1]);
          const float cosv = cosineSimilarity(move, allowed);
          if (cosv < cfg_.wrong_way_min_cosine) {
            tr.wrong_way = true;
            events.push_back({tr.track_id, "wrong_way", tr.box});
          }
        }
      }
    }
    return events;
  }

  Config cfg_{};
  std::unordered_map<int, RuleTrack> tracks_;
  int next_track_id_{1};
  std::string signal_state_{"unknown"};
};

static const std::string kZhPlate = "\xE8\xBD\xA6\xE7\x89\x8C";          // 车牌
static const std::string kZhBlue = "\xE8\x93\x9D\xE7\x89\x8C";           // 蓝牌
static const std::string kZhYellow = "\xE9\xBB\x84\xE7\x89\x8C";         // 黄牌
static const std::string kZhGreen = "\xE7\xBB\xBF\xE7\x89\x8C";          // 绿牌
static const std::string kZhWhite = "\xE7\x99\xBD\xE7\x89\x8C";          // 白牌
static const std::string kZhBlack = "\xE9\xBB\x91\xE7\x89\x8C";          // 黑牌
static const std::string kZhUnknown = "\xE6\x9C\xAA\xE7\x9F\xA5\xE7\x89\x8C"; // 未知牌

// OpenCV Hershey fonts can't render CJK reliably on RK builds.
// Convert common Chinese plate chars to ASCII for stable HDMI display.
enum PlateColorId {
  kPlateColorUnknown = 0,
  kPlateColorBlue = 1,
  kPlateColorYellow = 2,
  kPlateColorGreen = 3,
  kPlateColorWhite = 4,
  kPlateColorBlack = 5
};

static PlateColorId plate_color_id_from_zh(const std::string& zh) {
  if (zh == kZhBlue) return kPlateColorBlue;
  if (zh == kZhYellow) return kPlateColorYellow;
  if (zh == kZhGreen) return kPlateColorGreen;
  if (zh == kZhWhite) return kPlateColorWhite;
  if (zh == kZhBlack) return kPlateColorBlack;
  return kPlateColorUnknown;
}

static const std::string& plate_color_zh_from_id(PlateColorId id) {
  switch (id) {
    case kPlateColorBlue: return kZhBlue;
    case kPlateColorYellow: return kZhYellow;
    case kPlateColorGreen: return kZhGreen;
    case kPlateColorWhite: return kZhWhite;
    case kPlateColorBlack: return kZhBlack;
    default: return kZhUnknown;
  }
}

static int utf8_codepoint_count(const std::string& text) {
  int cnt = 0;
  for (unsigned char ch : text) {
    if ((ch & 0xC0U) != 0x80U) {
      ++cnt;
    }
  }
  return cnt;
}

static cv::Ptr<cv::freetype::FreeType2> g_ft2;
static bool g_ft2_ready = false;

static bool has_non_ascii(const std::string& text) {
  for (unsigned char ch : text) {
    if ((ch & 0x80U) != 0) {
      return true;
    }
  }
  return false;
}

static std::string plate_text_ascii_fallback(const std::string& text) {
  std::string out;
  out.reserve(text.size());
  for (unsigned char ch : text) {
    out.push_back((ch < 128U && std::isprint(ch) != 0) ? static_cast<char>(ch) : '?');
  }
  return out;
}

static void init_utf8_renderer(const std::string& font_path_hint = "") {
  std::vector<std::string> candidates;
  if (!font_path_hint.empty()) {
    candidates.push_back(font_path_hint);
  }
  candidates.push_back("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc");
  candidates.push_back("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc");
  candidates.push_back("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc");

  for (const auto& p : candidates) {
    if (!std::filesystem::exists(p)) {
      continue;
    }
    try {
      auto ft = cv::freetype::createFreeType2();
      ft->loadFontData(p, 0);
      g_ft2 = ft;
      g_ft2_ready = true;
      std::cout << "[INFO] UTF8 text renderer enabled with font: " << p << std::endl;
      return;
    } catch (const std::exception& e) {
      std::cerr << "[WARN] load font failed: " << p << " err=" << e.what() << std::endl;
    }
  }
  std::cout << "[WARN] UTF8 text renderer unavailable. Chinese chars may render as '?'" << std::endl;
}

static std::string estimate_plate_color_zh(const cv::Mat& bgr) {
  if (bgr.empty()) {
    return kZhUnknown;
  }
  // Crop to center region to reduce border/body-color interference.
  int crop_x = std::max(0, bgr.cols / 12);
  int crop_y = std::max(0, bgr.rows / 6);
  cv::Rect core(crop_x, crop_y, bgr.cols - 2 * crop_x, bgr.rows - 2 * crop_y);
  core = core & cv::Rect(0, 0, bgr.cols, bgr.rows);
  if (core.width < 8 || core.height < 8) {
    core = cv::Rect(0, 0, bgr.cols, bgr.rows);
  }

  cv::Mat roi = bgr(core);
  cv::Mat small_bgr;
  cv::resize(roi, small_bgr, cv::Size(96, 32), 0, 0, cv::INTER_AREA);

  cv::Mat hsv;
  cv::cvtColor(small_bgr, hsv, cv::COLOR_BGR2HSV);

  const int total = hsv.rows * hsv.cols;
  if (total <= 0) {
    return kZhUnknown;
  }

  int white = 0;
  int black = 0;
  int bright_low_sat = 0;  // white-char like
  int dark_low_v = 0;      // black-char like
  int chroma = 0;
  int blue_pix = 0, yellow_pix = 0, green_pix = 0;
  float blue_score = 0.0F, yellow_score = 0.0F, green_score = 0.0F;
  double chroma_b = 0.0, chroma_g = 0.0, chroma_r = 0.0;
  int chroma_pix = 0;
  double bg_b = 0.0, bg_g = 0.0, bg_r = 0.0, bg_s = 0.0, bg_v = 0.0;
  int bg_pix = 0;

  for (int y = 0; y < hsv.rows; ++y) {
    const cv::Vec3b* hsv_row = hsv.ptr<cv::Vec3b>(y);
    const cv::Vec3b* bgr_row = small_bgr.ptr<cv::Vec3b>(y);
    for (int x = 0; x < hsv.cols; ++x) {
      const int h = hsv_row[x][0];
      const int s = hsv_row[x][1];
      const int v = hsv_row[x][2];

      if (s <= 30 && v >= 190) {
        ++white;
      }
      if (v <= 45) {
        ++black;
      }
      if (s <= 40 && v >= 185) {
        ++bright_low_sat;
      }
      if (v <= 72 && s <= 135) {
        ++dark_low_v;
      }

      const bool likely_text = (v <= 72) || (s <= 42 && v >= 185);
      if (!likely_text && v >= 58) {
        bg_b += bgr_row[x][0];
        bg_g += bgr_row[x][1];
        bg_r += bgr_row[x][2];
        bg_s += s;
        bg_v += v;
        ++bg_pix;
      }

      if (s < 45 || v < 55) {
        continue;
      }

      ++chroma;
      const float w = 0.35F + 0.65F * (static_cast<float>(s) / 255.0F);

      if (h >= 88 && h <= 145) {
        ++blue_pix;
        blue_score += w;
      }
      if (h >= 12 && h <= 46 && s >= 55) {
        ++yellow_pix;
        yellow_score += w;
      }
      if (h >= 40 && h <= 92 && s >= 48 && v >= 60) {
        ++green_pix;
        green_score += (h < 52) ? (w * 0.85F) : w;  // reduce yellow-edge spill
      }

      chroma_b += bgr_row[x][0];
      chroma_g += bgr_row[x][1];
      chroma_r += bgr_row[x][2];
      ++chroma_pix;
    }
  }

  const float inv_total = 1.0F / static_cast<float>(total);
  const float white_ratio = static_cast<float>(white) * inv_total;
  const float black_ratio = static_cast<float>(black) * inv_total;
  const float bright_ratio = static_cast<float>(bright_low_sat) * inv_total;
  const float dark_ratio = static_cast<float>(dark_low_v) * inv_total;
  const float chroma_ratio = static_cast<float>(chroma) * inv_total;

  if (chroma_ratio < 0.08F) {
    if (white_ratio > 0.28F && white_ratio > black_ratio * 1.08F) {
      return kZhWhite;
    }
    if (black_ratio > 0.28F) {
      return kZhBlack;
    }
    return kZhUnknown;
  }

  double mb = 0.0, mg = 0.0, mr = 0.0;
  if (bg_pix > 24) {
    mb = bg_b / static_cast<double>(bg_pix);
    mg = bg_g / static_cast<double>(bg_pix);
    mr = bg_r / static_cast<double>(bg_pix);
  } else if (chroma_pix > 12) {
    mb = chroma_b / static_cast<double>(chroma_pix);
    mg = chroma_g / static_cast<double>(chroma_pix);
    mr = chroma_r / static_cast<double>(chroma_pix);
  } else {
    const cv::Scalar m = cv::mean(small_bgr);
    mb = m[0];
    mg = m[1];
    mr = m[2];
  }

  int bgr_vote = -1;  // -1 none, 0 blue, 1 yellow, 2 green
  if (mb > mg * 1.10 && mb > mr * 1.22) {
    bgr_vote = 0;
  } else if (mr > mb * 1.22 && mg > mb * 1.20 && std::abs(mr - mg) < 45.0) {
    bgr_vote = 1;
  } else if (mg > mr * 1.16 && mg > mb * 1.08) {
    bgr_vote = 2;
  }

  float best_score = blue_score;
  float second_score = std::max(yellow_score, green_score);
  int best_id = 0;  // 0 blue, 1 yellow, 2 green
  int best_pix = blue_pix;
  if (yellow_score > best_score) {
    second_score = std::max(best_score, green_score);
    best_score = yellow_score;
    best_id = 1;
    best_pix = yellow_pix;
  }
  if (green_score > best_score) {
    second_score = std::max(best_score, yellow_score);
    best_score = green_score;
    best_id = 2;
    best_pix = green_pix;
  }

  const float best_pix_ratio = static_cast<float>(best_pix) / static_cast<float>(std::max(1, chroma));
  const bool hue_strong = best_score > 0.0F &&
                          best_pix_ratio >= 0.24F &&
                          best_score >= (second_score * 1.15F);

  auto id_to_color = [](int id) -> std::string {
    if (id == 0) return kZhBlue;
    if (id == 1) return kZhYellow;
    if (id == 2) return kZhGreen;
    return kZhUnknown;
  };

  // Pair-fix #1: blue vs yellow.
  // Blue plate usually has bright (white) characters; yellow plate usually has dark characters.
  if (bright_ratio > 0.10F && bright_ratio > dark_ratio * 1.18F && chroma_ratio > 0.12F) {
    if (blue_score >= yellow_score * 0.78F) {
      return kZhBlue;
    }
  }
  if (dark_ratio > 0.12F && dark_ratio > bright_ratio * 1.12F && chroma_ratio > 0.14F) {
    if (yellow_score >= blue_score * 0.82F && bgr_vote != 0) {
      return kZhYellow;
    }
  }

  // Pair-fix #2: green vs white.
  // If chroma is sufficient and green is competitive, avoid collapsing to white.
  if (chroma_ratio > 0.20F && green_score >= blue_score * 0.75F && green_score >= yellow_score * 0.72F) {
    if (bgr_vote == 2 || green_pix > static_cast<int>(0.22F * static_cast<float>(chroma))) {
      return kZhGreen;
    }
  }

  if (hue_strong) {
    if (bgr_vote < 0 || bgr_vote == best_id || best_score >= (second_score * 1.35F)) {
      return id_to_color(best_id);
    }
  }
  if (bgr_vote >= 0 && best_pix_ratio >= 0.18F) {
    return id_to_color(bgr_vote);
  }
  if (hue_strong) {
    return id_to_color(best_id);
  }

  if (white_ratio > 0.28F &&
      white_ratio > black_ratio * 1.10F &&
      chroma_ratio < 0.24F &&
      green_score < yellow_score * 1.05F) {
    return kZhWhite;
  }
  if (black_ratio > 0.30F && chroma_ratio < 0.20F && blue_score < yellow_score * 1.20F) {
    return kZhBlack;
  }
  return kZhUnknown;
}
static inline float sigmoidf_fast(float x) {
  return 1.0F / (1.0F + std::exp(-x));
}

static inline float iou_xyxy(const FlatDet& a, const FlatDet& b) {
  float xx1 = std::max(a.x1, b.x1);
  float yy1 = std::max(a.y1, b.y1);
  float xx2 = std::min(a.x2, b.x2);
  float yy2 = std::min(a.y2, b.y2);
  float w = std::max(0.0F, xx2 - xx1);
  float h = std::max(0.0F, yy2 - yy1);
  float inter = w * h;
  float area_a = std::max(0.0F, a.x2 - a.x1) * std::max(0.0F, a.y2 - a.y1);
  float area_b = std::max(0.0F, b.x2 - b.x1) * std::max(0.0F, b.y2 - b.y1);
  float uni = area_a + area_b - inter;
  return uni <= 1e-6F ? 0.0F : inter / uni;
}

static int decode_yolov5_flat_output(const float* out0,
                                     int num_preds,
                                     int num_classes,
                                     float conf_thres,
                                     float nms_thres,
                                     int model_w,
                                     int model_h,
                                     ztu::nn::object_detect_result_list* od_results) {
  std::vector<FlatDet> cands;
  cands.reserve(num_preds / 6);
  const int step = 5 + num_classes;

  for (int i = 0; i < num_preds; ++i) {
    const float* row = out0 + i * step;
    float x = row[0];
    float y = row[1];
    float w = row[2];
    float h = row[3];
    float obj = row[4];

    if (!(obj >= 0.0F && obj <= 1.0F)) {
      obj = sigmoidf_fast(obj);
    }
    if (obj < conf_thres) {
      continue;
    }

    int best_cls = 0;
    float best_cls_prob = row[5];
    for (int c = 1; c < num_classes; ++c) {
      if (row[5 + c] > best_cls_prob) {
        best_cls_prob = row[5 + c];
        best_cls = c;
      }
    }
    if (!(best_cls_prob >= 0.0F && best_cls_prob <= 1.0F)) {
      best_cls_prob = sigmoidf_fast(best_cls_prob);
    }

    float score = obj * best_cls_prob;
    if (score < conf_thres) {
      continue;
    }

    if (w <= 1.0F || h <= 1.0F || !std::isfinite(w) || !std::isfinite(h)) {
      continue;
    }

    FlatDet d;
    d.x1 = x - w * 0.5F;
    d.y1 = y - h * 0.5F;
    d.x2 = x + w * 0.5F;
    d.y2 = y + h * 0.5F;
    d.x1 = std::max(0.0F, std::min(d.x1, static_cast<float>(model_w)));
    d.y1 = std::max(0.0F, std::min(d.y1, static_cast<float>(model_h)));
    d.x2 = std::max(0.0F, std::min(d.x2, static_cast<float>(model_w)));
    d.y2 = std::max(0.0F, std::min(d.y2, static_cast<float>(model_h)));
    if (d.x2 - d.x1 < 2.0F || d.y2 - d.y1 < 2.0F) {
      continue;
    }
    d.score = score;
    d.cls = best_cls;
    cands.push_back(d);
  }

  std::sort(cands.begin(), cands.end(),
            [](const FlatDet& a, const FlatDet& b) { return a.score > b.score; });

  std::vector<FlatDet> kept;
  kept.reserve(std::min<size_t>(cands.size(), 300));
  for (const auto& d : cands) {
    bool suppress = false;
    for (const auto& k : kept) {
      if (d.cls == k.cls && iou_xyxy(d, k) > nms_thres) {
        suppress = true;
        break;
      }
    }
    if (!suppress) {
      kept.push_back(d);
    }
    if (kept.size() >= 300) {
      break;
    }
  }

  od_results->results.clear();
  od_results->results.reserve(kept.size());
  for (const auto& d : kept) {
    ztu::nn::object_detect_result r;
    r.box.left = static_cast<int>(d.x1);
    r.box.top = static_cast<int>(d.y1);
    r.box.right = static_cast<int>(d.x2);
    r.box.bottom = static_cast<int>(d.y2);
    r.prop = d.score;
    r.cls_id = d.cls;
    od_results->results.push_back(r);
  }
  od_results->count = static_cast<int>(od_results->results.size());
  return od_results->count;
}

static int decode_yolov5_heads_nahwc(const std::array<const float*, 3>& heads,
                                     const std::array<int, 3>& grid_h,
                                     const std::array<int, 3>& grid_w,
                                     int num_classes,
                                     float conf_thres,
                                     float nms_thres,
                                     int model_w,
                                     int model_h,
                                     ztu::nn::object_detect_result_list* od_results) {
  static constexpr float kAnchors[3][3][2] = {
      {{10.0F, 13.0F}, {16.0F, 30.0F}, {33.0F, 23.0F}},
      {{30.0F, 61.0F}, {62.0F, 45.0F}, {59.0F, 119.0F}},
      {{116.0F, 90.0F}, {156.0F, 198.0F}, {373.0F, 326.0F}},
  };
  static constexpr int kStrides[3] = {8, 16, 32};

  std::vector<FlatDet> cands;
  cands.reserve(600);
  const int step = 5 + num_classes;

  for (int s = 0; s < 3; ++s) {
    const float* p = heads[s];
    const int gh = grid_h[s];
    const int gw = grid_w[s];
    const int stride = kStrides[s];
    if (!p || gh <= 0 || gw <= 0) {
      continue;
    }

    for (int a = 0; a < 3; ++a) {
      for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
          const int idx = ((((a * gh) + y) * gw) + x) * step;
          const float tx = p[idx + 0];
          const float ty = p[idx + 1];
          const float tw = p[idx + 2];
          const float th = p[idx + 3];
          const float to = p[idx + 4];

          const float obj = sigmoidf_fast(to);
          if (obj < conf_thres) {
            continue;
          }

          int best_cls = 0;
          float best_prob = sigmoidf_fast(p[idx + 5]);
          for (int c = 1; c < num_classes; ++c) {
            const float prob = sigmoidf_fast(p[idx + 5 + c]);
            if (prob > best_prob) {
              best_prob = prob;
              best_cls = c;
            }
          }
          const float score = obj * best_prob;
          if (score < conf_thres) {
            continue;
          }

          const float sx = sigmoidf_fast(tx);
          const float sy = sigmoidf_fast(ty);
          const float sw = sigmoidf_fast(tw);
          const float sh = sigmoidf_fast(th);

          const float bx = (sx * 2.0F - 0.5F + static_cast<float>(x)) * static_cast<float>(stride);
          const float by = (sy * 2.0F - 0.5F + static_cast<float>(y)) * static_cast<float>(stride);
          const float bw = std::pow(sw * 2.0F, 2.0F) * kAnchors[s][a][0];
          const float bh = std::pow(sh * 2.0F, 2.0F) * kAnchors[s][a][1];
          if (bw <= 1.0F || bh <= 1.0F) {
            continue;
          }

          FlatDet d;
          d.x1 = bx - bw * 0.5F;
          d.y1 = by - bh * 0.5F;
          d.x2 = bx + bw * 0.5F;
          d.y2 = by + bh * 0.5F;
          d.x1 = std::max(0.0F, std::min(d.x1, static_cast<float>(model_w)));
          d.y1 = std::max(0.0F, std::min(d.y1, static_cast<float>(model_h)));
          d.x2 = std::max(0.0F, std::min(d.x2, static_cast<float>(model_w)));
          d.y2 = std::max(0.0F, std::min(d.y2, static_cast<float>(model_h)));
          if (d.x2 - d.x1 < 2.0F || d.y2 - d.y1 < 2.0F) {
            continue;
          }
          d.score = score;
          d.cls = best_cls;
          cands.push_back(d);
        }
      }
    }
  }

  std::sort(cands.begin(), cands.end(),
            [](const FlatDet& a, const FlatDet& b) { return a.score > b.score; });

  std::vector<FlatDet> kept;
  kept.reserve(std::min<size_t>(cands.size(), 300));
  for (const auto& d : cands) {
    bool suppress = false;
    for (const auto& k : kept) {
      if (d.cls == k.cls && iou_xyxy(d, k) > nms_thres) {
        suppress = true;
        break;
      }
    }
    if (!suppress) {
      kept.push_back(d);
    }
    if (kept.size() >= 300) {
      break;
    }
  }

  od_results->results.clear();
  od_results->results.reserve(kept.size());
  for (const auto& d : kept) {
    ztu::nn::object_detect_result r;
    r.box.left = static_cast<int>(d.x1);
    r.box.top = static_cast<int>(d.y1);
    r.box.right = static_cast<int>(d.x2);
    r.box.bottom = static_cast<int>(d.y2);
    r.prop = d.score;
    r.cls_id = d.cls;
    od_results->results.push_back(r);
  }
  od_results->count = static_cast<int>(od_results->results.size());
  return od_results->count;
}

class AsyncNpuInfer {
 public:
  void setThresholds(float conf, float nms) {
    conf_thresh_.store(conf, std::memory_order_relaxed);
    nms_thresh_.store(nms, std::memory_order_relaxed);
  }

  void configureOcr(const std::string& model_path,
                    const std::string& charset_path,
                    int every,
                    float plate_conf,
                    int max_plates) {
    ocr_model_path_ = model_path;
    ocr_charset_path_ = charset_path;
    ocr_every_ = std::max(1, every);
    ocr_plate_conf_.store(std::max(0.01F, std::min(0.95F, plate_conf)),
                          std::memory_order_relaxed);
    ocr_max_plates_ = std::max(1, max_plates);
  }

  bool ocrEnabled() const { return ocr_enabled_.load(std::memory_order_relaxed); }

  bool getLatestPlateOcr(std::vector<PlateOcrResult>& out) const {
    std::lock_guard<std::mutex> lock(ocr_mtx_);
    out = latest_ocr_;
    return !out.empty();
  }

  bool start(const std::string& model_path) {
    try {
      rknn_ = std::make_unique<ztu::rk::EzRknn>(model_path,
                                                ztu::rk::EzRknn::Layout::CHW2HWC);
      if (rknn_->input_attrs.empty()) {
        std::cerr << "[WARN] RKNN has empty input attrs" << std::endl;
        return false;
      }
      model_h_ = static_cast<int>(rknn_->input_attrs[0].dims[1]);
      model_w_ = static_cast<int>(rknn_->input_attrs[0].dims[2]);
    } catch (const std::exception& e) {
      std::cerr << "[WARN] RKNN init failed: " << e.what() << std::endl;
      return false;
    }

    if (!ocr_model_path_.empty() && !ocr_charset_path_.empty()) {
      try {
        std::ifstream fin(ocr_charset_path_);
        if (!fin.is_open()) {
          std::cerr << "[WARN] OCR charset open failed: " << ocr_charset_path_ << std::endl;
        } else {
          std::string line;
          while (std::getline(fin, line)) {
            if (!line.empty() && line.back() == '\r') {
              line.pop_back();
            }
            if (!line.empty()) {
              ocr_charset_.push_back(line);
            }
          }
        }

        if (!ocr_charset_.empty()) {
          ocr_rknn_ = std::make_unique<ztu::rk::EzRknn>(ocr_model_path_,
                                                        ztu::rk::EzRknn::Layout::CHW2HWC);
          if (!ocr_rknn_->input_attrs.empty()) {
            ocr_h_ = static_cast<int>(ocr_rknn_->input_attrs[0].dims[1]);
            ocr_w_ = static_cast<int>(ocr_rknn_->input_attrs[0].dims[2]);
            if (ocr_h_ > 0 && ocr_w_ > 0) {
              ocr_enabled_.store(true, std::memory_order_relaxed);
              std::cout << "[INFO] OCR enabled: model=" << ocr_model_path_
                        << " charset=" << ocr_charset_path_
                        << " every=" << ocr_every_
                        << " plate_conf=" << ocr_plate_conf_.load(std::memory_order_relaxed)
                        << " max_plates=" << ocr_max_plates_
                        << " input=" << ocr_w_ << "x" << ocr_h_
                        << std::endl;
            }
          }
        }
      } catch (const std::exception& e) {
        std::cerr << "[WARN] OCR init failed: " << e.what() << std::endl;
      }
    }

    running_.store(true);
    worker_ = std::thread([this]() { loop(); });
    return true;
  }

  bool submit(const cv::Mat& bgr) {
    if (!running_.load()) {
      return false;
    }

    std::lock_guard<std::mutex> lock(input_mtx_);
    // If previous submitted frame not consumed yet, drop this one directly
    // to avoid display-thread copy overhead.
    if (submit_seq_ != consume_seq_) {
      submit_drop_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }

    bgr.copyTo(latest_input_);
    ++submit_seq_;
    submit_count_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  double fps() const { return infer_fps_.value(); }

  uint64_t submitted() const { return submit_count_.load(std::memory_order_relaxed); }

  uint64_t inferred() const { return infer_count_.load(std::memory_order_relaxed); }

  uint64_t droppedQueue() const {
    uint64_t s = submitted();
    uint64_t i = inferred();
    return s > i ? (s - i) : 0;
  }

  uint64_t droppedSubmit() const {
    return submit_drop_.load(std::memory_order_relaxed);
  }

  uint64_t dropped() const { return droppedQueue() + droppedSubmit(); }

  double latency_ms() const { return last_latency_ms_.load(std::memory_order_relaxed); }

  bool getLatestDetections(ztu::nn::object_detect_result_list& out) const {
    std::lock_guard<std::mutex> lock(det_mtx_);
    out = latest_dets_;
    return !out.results.empty();
  }

  int latestDetCount() const {
    std::lock_guard<std::mutex> lock(det_mtx_);
    return static_cast<int>(latest_dets_.results.size());
  }

  int latestOcrCount() const {
    std::lock_guard<std::mutex> lock(ocr_mtx_);
    return static_cast<int>(latest_ocr_.size());
  }

  void stop() {
    running_.store(false);
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  ~AsyncNpuInfer() { stop(); }

 private:
  void loop() {
    while (running_.load()) {
      cv::Mat frame;
      uint64_t seq = 0;

      {
        std::lock_guard<std::mutex> lock(input_mtx_);
        if (submit_seq_ == consume_seq_ || latest_input_.empty()) {
          // no new frame
        } else {
          seq = submit_seq_;
          latest_input_.copyTo(frame);
          consume_seq_ = seq;
        }
      }

      if (frame.empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }

      auto resize_param = ztu::cv::calculateResize(
          frame.cols, frame.rows, model_w_, model_h_, ztu::cv::ResizeMode::KEEP_RATIO_PAD);
      cv::Mat resized;
      if (frame.cols == model_w_ && frame.rows == model_h_) {
        resized = frame;
      } else {
        resized = ztu::cv::resize(frame, resize_param);
      }
      cv::cvtColor(resized, resized, cv::COLOR_BGR2RGB);

      auto t0 = std::chrono::steady_clock::now();
      try {
        auto out = rknn_->inference(resized.data);
        ztu::nn::object_detect_result_list detections;
        const float conf = conf_thresh_.load(std::memory_order_relaxed);
        const float nms = nms_thresh_.load(std::memory_order_relaxed);
        const int num_classes = static_cast<int>(kClasses.size());
        const int expect_flat = 25200 * (5 + num_classes);
        bool decoded = false;

        // Preferred path: parse YOLOv5 3-head outputs in [1,3,H,W,5+nc].
        if (out.size() >= 4 &&
            rknn_->output_attrs.size() >= 4 &&
            rknn_->output_attrs[1].n_dims == 5 &&
            rknn_->output_attrs[2].n_dims == 5 &&
            rknn_->output_attrs[3].n_dims == 5 &&
            static_cast<int>(rknn_->output_attrs[1].dims[1]) == 3 &&
            static_cast<int>(rknn_->output_attrs[2].dims[1]) == 3 &&
            static_cast<int>(rknn_->output_attrs[3].dims[1]) == 3 &&
            static_cast<int>(rknn_->output_attrs[1].dims[4]) == (5 + num_classes)) {
          std::array<const float*, 3> heads = {out[1], out[2], out[3]};
          std::array<int, 3> gh = {
              static_cast<int>(rknn_->output_attrs[1].dims[2]),
              static_cast<int>(rknn_->output_attrs[2].dims[2]),
              static_cast<int>(rknn_->output_attrs[3].dims[2])};
          std::array<int, 3> gw = {
              static_cast<int>(rknn_->output_attrs[1].dims[3]),
              static_cast<int>(rknn_->output_attrs[2].dims[3]),
              static_cast<int>(rknn_->output_attrs[3].dims[3])};
          decode_yolov5_heads_nahwc(heads, gh, gw, num_classes, conf, nms,
                                    model_w_, model_h_, &detections);
          decoded = true;
        }

        // Secondary path for exported flat output: [1,25200,5+nc].
        if (out.size() >= 1 &&
            !rknn_->output_attrs.empty() &&
            static_cast<int>(rknn_->output_attrs[0].n_elems) == expect_flat) {
          if (!decoded) {
            decode_yolov5_flat_output(out[0], 25200, num_classes, conf, nms,
                                      model_w_, model_h_, &detections);
            decoded = true;
          }
        }

        if (!decoded) {
          // Fallback to legacy 3-head postprocess path.
          const float** post_in = const_cast<const float**>(out.data());
          std::array<const float*, 3> head_outputs{};
          if (out.size() >= 4) {
            head_outputs = {out[1], out[2], out[3]};
            post_in = head_outputs.data();
          }
          ztu::nn::yolov5_ztopt_3out_postprocess::postprocess(
              post_in, conf, nms, &detections, model_w_, model_h_, num_classes);
        }

        for (auto& det : detections.results) {
          auto [left, top] = ztu::cv::reverseMapPoint(det.box.left, det.box.top, resize_param);
          auto [right, bottom] = ztu::cv::reverseMapPoint(det.box.right, det.box.bottom, resize_param);
          det.box.left = left;
          det.box.top = top;
          det.box.right = right;
          det.box.bottom = bottom;
        }

        maybeRunOcr(frame, detections);

        {
          std::lock_guard<std::mutex> lock(det_mtx_);
          latest_dets_ = std::move(detections);
        }
      } catch (const std::exception& e) {
        std::cerr << "[WARN] RKNN inference failed: " << e.what() << std::endl;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }
      auto t1 = std::chrono::steady_clock::now();
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      last_latency_ms_.store(ms, std::memory_order_relaxed);

      infer_fps_.tick();
      infer_count_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  static cv::Rect clampRect(const cv::Rect& r, int w, int h) {
    int x1 = std::max(0, std::min(r.x, w - 1));
    int y1 = std::max(0, std::min(r.y, h - 1));
    int x2 = std::max(0, std::min(r.x + r.width, w));
    int y2 = std::max(0, std::min(r.y + r.height, h));
    if (x2 <= x1 || y2 <= y1) {
      return cv::Rect();
    }
    return cv::Rect(x1, y1, x2 - x1, y2 - y1);
  }

  struct PlateColorTrackState {
    cv::Rect box;
    int ttl{0};
    std::deque<PlateColorId> hist;
  };

  static float rectIou(const cv::Rect& a, const cv::Rect& b) {
    const int xx1 = std::max(a.x, b.x);
    const int yy1 = std::max(a.y, b.y);
    const int xx2 = std::min(a.x + a.width, b.x + b.width);
    const int yy2 = std::min(a.y + a.height, b.y + b.height);
    const int w = std::max(0, xx2 - xx1);
    const int h = std::max(0, yy2 - yy1);
    const float inter = static_cast<float>(w * h);
    const float area_a = static_cast<float>(std::max(0, a.width) * std::max(0, a.height));
    const float area_b = static_cast<float>(std::max(0, b.width) * std::max(0, b.height));
    const float uni = area_a + area_b - inter;
    return (uni <= 1e-6F) ? 0.0F : (inter / uni);
  }

  static PlateColorId majorityPlateColor(const std::deque<PlateColorId>& hist,
                                         PlateColorId fallback) {
    std::array<int, 6> cnt{};
    for (PlateColorId id : hist) {
      const int k = static_cast<int>(id);
      if (k >= 1 && k <= 5) {
        cnt[static_cast<size_t>(k)] += 1;
      }
    }

    int best_id = static_cast<int>(fallback);
    int best_cnt = (best_id >= 1 && best_id <= 5) ? 1 : 0;
    for (int id = 1; id <= 5; ++id) {
      if (cnt[static_cast<size_t>(id)] > best_cnt) {
        best_cnt = cnt[static_cast<size_t>(id)];
        best_id = id;
      }
    }

    if (best_id < 1 || best_id > 5) {
      return kPlateColorUnknown;
    }
    return static_cast<PlateColorId>(best_id);
  }

  void stabilizePlateColors(std::vector<PlateOcrResult>& current) {
    if (current.empty()) {
      return;
    }

    for (auto& tr : plate_color_tracks_) {
      tr.ttl = std::max(0, tr.ttl - 1);
    }
    std::vector<char> used(plate_color_tracks_.size(), 0);

    for (auto& r : current) {
      PlateColorId raw = plate_color_id_from_zh(r.plate_color_zh);
      const int char_cnt = utf8_codepoint_count(r.text);
      if (char_cnt >= 8 && (raw == kPlateColorUnknown || raw == kPlateColorWhite)) {
        raw = kPlateColorGreen;
      }

      int best_idx = -1;
      float best_iou = 0.0F;
      for (size_t i = 0; i < plate_color_tracks_.size(); ++i) {
        if (used[i] != 0 || plate_color_tracks_[i].ttl <= 0) {
          continue;
        }
        const float iou = rectIou(r.box, plate_color_tracks_[i].box);
        if (iou > best_iou) {
          best_iou = iou;
          best_idx = static_cast<int>(i);
        }
      }

      if (best_idx < 0 || best_iou < 0.25F) {
        plate_color_tracks_.push_back(PlateColorTrackState{r.box, 0, {}});
        used.push_back(1);
        best_idx = static_cast<int>(plate_color_tracks_.size()) - 1;
      } else {
        used[static_cast<size_t>(best_idx)] = 1;
      }

      auto& tr = plate_color_tracks_[static_cast<size_t>(best_idx)];
      tr.box = r.box;
      tr.ttl = 8;
      if (raw != kPlateColorUnknown) {
        tr.hist.push_back(raw);
      }
      if (char_cnt >= 8) {
        tr.hist.push_back(kPlateColorGreen);
      }
      while (tr.hist.size() > 7) {
        tr.hist.pop_front();
      }

      PlateColorId stable = majorityPlateColor(tr.hist, raw);
      if (char_cnt >= 8 && (stable == kPlateColorUnknown || stable == kPlateColorWhite)) {
        stable = kPlateColorGreen;
      }
      r.plate_color_zh = plate_color_zh_from_id(stable);
    }

    plate_color_tracks_.erase(
        std::remove_if(plate_color_tracks_.begin(), plate_color_tracks_.end(),
                       [](const PlateColorTrackState& tr) { return tr.ttl <= 0; }),
        plate_color_tracks_.end());
    if (plate_color_tracks_.size() > 24) {
      plate_color_tracks_.erase(plate_color_tracks_.begin(),
                                plate_color_tracks_.begin() +
                                    static_cast<std::ptrdiff_t>(plate_color_tracks_.size() - 24));
    }
  }

  std::string decodeCtc(const float* logits, int n_elems) const {
    if (!logits || n_elems <= 0 || ocr_charset_.empty()) {
      return "";
    }
    const int num_classes = static_cast<int>(ocr_charset_.size()) + 1;  // blank=0
    if (num_classes <= 1 || n_elems < num_classes) {
      return "";
    }
    const int steps = n_elems / num_classes;
    if (steps <= 0) {
      return "";
    }

    std::string text;
    int prev = 0;
    for (int t = 0; t < steps; ++t) {
      const float* p = logits + t * num_classes;
      int best = 0;
      float best_v = p[0];
      for (int c = 1; c < num_classes; ++c) {
        if (p[c] > best_v) {
          best_v = p[c];
          best = c;
        }
      }
      if (best != 0 && best != prev) {
        text += ocr_charset_[best - 1];
      }
      prev = best;
    }
    return text;
  }

  std::string inferOnePlate(const cv::Mat& frame, const cv::Rect& raw_box) {
    if (!ocr_enabled_.load(std::memory_order_relaxed) || !ocr_rknn_) {
      return "";
    }
    if (frame.empty() || raw_box.width < 8 || raw_box.height < 8) {
      return "";
    }

    int pad_x = static_cast<int>(raw_box.width * 0.08F);
    int pad_y = static_cast<int>(raw_box.height * 0.20F);
    cv::Rect expanded(raw_box.x - pad_x,
                      raw_box.y - pad_y,
                      raw_box.width + 2 * pad_x,
                      raw_box.height + 2 * pad_y);
    cv::Rect box = clampRect(expanded, frame.cols, frame.rows);
    if (box.empty()) {
      return "";
    }

    cv::Mat crop = frame(box);
    cv::Mat ocr_in;
    cv::resize(crop, ocr_in, cv::Size(ocr_w_, ocr_h_), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(ocr_in, ocr_in, cv::COLOR_BGR2RGB);

    auto out = ocr_rknn_->inference(ocr_in.data);
    if (out.empty() || !out[0] || ocr_rknn_->output_attrs.empty()) {
      return "";
    }

    const int n_elems = static_cast<int>(ocr_rknn_->output_attrs[0].n_elems);
    return decodeCtc(out[0], n_elems);
  }

  void maybeRunOcr(const cv::Mat& frame,
                   const ztu::nn::object_detect_result_list& detections) {
    if (!ocr_enabled_.load(std::memory_order_relaxed) || !ocr_rknn_) {
      return;
    }
    if (frame.empty()) {
      return;
    }

    std::vector<ztu::nn::object_detect_result> plates;
    plates.reserve(8);
    const float plate_conf = ocr_plate_conf_.load(std::memory_order_relaxed);
    for (const auto& d : detections.results) {
      if (d.cls_id == kClsPlate && d.prop >= plate_conf) {
        plates.push_back(d);
      }
    }

    if (plates.empty()) {
      plate_color_tracks_.clear();
      std::lock_guard<std::mutex> lock(ocr_mtx_);
      latest_ocr_.clear();
      return;
    }

    ++ocr_frame_id_;
    if ((ocr_frame_id_ % static_cast<uint64_t>(ocr_every_)) != 0) {
      return;
    }

    std::sort(plates.begin(), plates.end(),
              [](const auto& a, const auto& b) { return a.prop > b.prop; });
    if (static_cast<int>(plates.size()) > ocr_max_plates_) {
      plates.resize(static_cast<size_t>(ocr_max_plates_));
    }

    std::vector<PlateOcrResult> current;
    current.reserve(plates.size());
    for (const auto& p : plates) {
      cv::Rect box(p.box.left, p.box.top,
                   std::max(0, p.box.right - p.box.left),
                   std::max(0, p.box.bottom - p.box.top));
      box = clampRect(box, frame.cols, frame.rows);
      if (box.empty()) {
        continue;
      }
      std::string text = inferOnePlate(frame, box);
      if (text.empty()) {
        continue;
      }
      PlateOcrResult r;
      r.box = box;
      r.text = std::move(text);
      r.plate_color_zh = estimate_plate_color_zh(frame(box));
      r.det_score = p.prop;
      current.push_back(std::move(r));
    }

    stabilizePlateColors(current);

    std::lock_guard<std::mutex> lock(ocr_mtx_);
    latest_ocr_ = std::move(current);
  }

  std::unique_ptr<ztu::rk::EzRknn> rknn_;
  std::unique_ptr<ztu::rk::EzRknn> ocr_rknn_;
  int model_w_{640};
  int model_h_{640};
  int ocr_w_{128};
  int ocr_h_{24};

  std::atomic<bool> running_{false};
  std::atomic<bool> ocr_enabled_{false};
  std::thread worker_;

  std::mutex input_mtx_;
  cv::Mat latest_input_;
  uint64_t submit_seq_{0};
  uint64_t consume_seq_{0};

  std::atomic<uint64_t> submit_count_{0};
  std::atomic<uint64_t> infer_count_{0};
  std::atomic<uint64_t> submit_drop_{0};
  SourceFps infer_fps_;
  std::atomic<double> last_latency_ms_{0.0};
  std::atomic<float> conf_thresh_{0.03F};
  std::atomic<float> nms_thresh_{0.45F};
  std::atomic<float> ocr_plate_conf_{0.25F};
  mutable std::mutex det_mtx_;
  ztu::nn::object_detect_result_list latest_dets_;
  mutable std::mutex ocr_mtx_;
  std::vector<PlateOcrResult> latest_ocr_;
  std::vector<PlateColorTrackState> plate_color_tracks_;
  std::vector<std::string> ocr_charset_;
  std::string ocr_model_path_;
  std::string ocr_charset_path_;
  uint64_t ocr_frame_id_{0};
  int ocr_every_{2};
  int ocr_max_plates_{5};
};

volatile std::sig_atomic_t g_stop = 0;

void on_signal(int) { g_stop = 1; }

void rgb565_to_bgr(const uint8_t* src565, uint8_t* dstBgr, size_t pixels) {
  const auto* src = reinterpret_cast<const uint16_t*>(src565);
  for (size_t i = 0; i < pixels; ++i) {
    uint16_t p = src[i];
    uint8_t r = static_cast<uint8_t>(((p >> 11) & 0x1F) << 3);
    uint8_t g = static_cast<uint8_t>(((p >> 5) & 0x3F) << 2);
    uint8_t b = static_cast<uint8_t>((p & 0x1F) << 3);

    dstBgr[3 * i + 0] = b;
    dstBgr[3 * i + 1] = g;
    dstBgr[3 * i + 2] = r;
  }
}

void drawLabel(cv::Mat& img,
               const std::string& text,
               const cv::Point& org,
               const cv::Scalar& txtColor,
               const cv::Scalar& bgColor,
               double fontScale = 0.62,
               int thickness = 1,
               double alpha = 0.35) {
  int baseline = 0;
  const bool use_utf8 = g_ft2_ready && has_non_ascii(text);
  int font_px = std::max(14, static_cast<int>(std::round(28.0 * fontScale)));
  cv::Size ts;
  if (use_utf8) {
    ts = g_ft2->getTextSize(text, font_px, -1, &baseline);
  } else {
    ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);
  }

  int x = std::max(0, org.x - 8);
  int y = std::max(0, org.y - ts.height - 8);
  int w = std::min(img.cols - x, ts.width + 16);
  int h = std::min(img.rows - y, ts.height + baseline + 12);
  if (w <= 2 || h <= 2) {
    return;
  }

  cv::Rect r(x, y, w, h);
  cv::Mat roi = img(r);
  cv::Mat overlay = roi.clone();
  overlay.setTo(bgColor);
  cv::addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi);

  if (use_utf8) {
    g_ft2->putText(img, text, cv::Point(x + 8, y + h - baseline - 6),
                   font_px, txtColor, -1, cv::LINE_AA, true);
  } else {
    cv::putText(img, text, cv::Point(x + 8, y + h - baseline - 6),
                cv::FONT_HERSHEY_SIMPLEX, fontScale, txtColor, thickness, cv::LINE_AA);
  }
}

std::string findDefaultModel() {
  static const std::array<const char*, 7> cands = {
      "/home/linaro/traffic_det_0407v2/new_add_traffic5/yolo_det_int8.rknn",
      "/home/linaro/new_add_traffic5/yolo_det_int8.rknn",
      "./yolo_det_int8.rknn",
      "/home/linaro/new_add/best_rk3568.rknn",
      "/home/linaro/pcie_npu_demo/02_pcie_image_test_720p/app_pcie/build/best_rk3568.rknn",
      "/home/linaro/pcie_npu_demo/02_pcie_image_test_720p/app_pcie/best_rk3568.rknn",
      "./best_rk3568.rknn"};
  for (const char* p : cands) {
    if (std::filesystem::exists(p)) {
      return p;
    }
  }
  return "";
}

std::string findDefaultOcrModel() {
  static const std::array<const char*, 4> cands = {
      "/home/linaro/traffic_det_0407v2/new_add_traffic5/lprnet_ocr_int8.rknn",
      "/home/linaro/new_add_traffic5/lprnet_ocr_int8.rknn",
      "/home/linaro/new_add/lprnet_ocr_int8.rknn",
      "./lprnet_ocr_int8.rknn"};
  for (const char* p : cands) {
    if (std::filesystem::exists(p)) {
      return p;
    }
  }
  return "";
}

std::string findDefaultCharset() {
  static const std::array<const char*, 4> cands = {
      "/home/linaro/traffic_det_0407v2/new_add_traffic5/charset.txt",
      "/home/linaro/new_add_traffic5/charset.txt",
      "/home/linaro/new_add/charset.txt",
      "./charset.txt"};
  for (const char* p : cands) {
    if (std::filesystem::exists(p)) {
      return p;
    }
  }
  return "";
}
}  // namespace

int main(int argc, char** argv) {
  cv::setUseOptimized(true);

  int show = 1;
  int cropLeft = 0;
  int cvThreads = 1;
  bool enableNpu = true;
  bool enableOcr = true;
  bool drawHud = true;
  bool fastResize = true;
  bool showMediaPreview = false;
  bool enableButtonSwitch = true;
  bool enableUsbCamera = true;
  bool enableViolation = true;
  bool enableRedLightViolation = true;
  bool enableWrongWayViolation = true;
  int mediaPreviewSize = 240;
  int buttonCode = 115;  // KEY_VOLUMEUP on adc-keys
  int buttonDebounceMs = 260;
  int violationOverlayFrames = 45;
  int violationTrackMaxAge = 8;
  int displayEvery = 1;
  int npuEvery = 1;
  int ocrEvery = 2;
  int ocrDrawEvery = 2;
  int frameGapUs = 0;
  int lineGapUs = 0;
  float violationTrackIou = 0.20F;
  float violationTrackMinConf = 0.20F;
  float wrongWayMoveThres = 30.0F;
  float wrongWayMinCosine = -0.3F;
  float npuConf = 0.03F;
  float npuNms = 0.45F;
  float ocrPlateConf = 0.25F;
  int ocrMaxPlates = 4;
  int winX = 0;
  int winY = 0;
  int winW = 640;
  int winH = 640;
  bool fullscreen = false;
  std::string mediaUrl;
  std::string npuModel;
  std::string ocrModel;
  std::string ocrCharset;
  std::string fontPath;
  std::string buttonDev = "/dev/input/by-path/platform-adc-keys-event";
  std::string usbDev;
  int usbIndex = 0;
  int usbWidth = 640;
  int usbHeight = 640;
  int usbFps = 30;
  std::string redDirection = "down";
  std::array<float, 4> redStopLine = {0.0F, 0.58F, 1.0F, 0.64F};
  std::array<float, 4> redIntersectionRoi = {0.0F, 0.40F, 1.0F, 0.98F};
  std::array<float, 2> wrongWayAllowedDirection = {0.0F, -1.0F};

  if (const char* envUrl = std::getenv("NET_URL")) {
    mediaUrl = envUrl;
  }
  if (const char* envUsbDev = std::getenv("USB_DEV")) {
    usbDev = envUsbDev;
  }
  if (const char* envUsbIndex = std::getenv("USB_INDEX")) {
    usbIndex = std::max(0, std::atoi(envUsbIndex));
  }
  if (const char* envUsbW = std::getenv("USB_W")) {
    usbWidth = std::max(0, std::atoi(envUsbW));
  }
  if (const char* envUsbH = std::getenv("USB_H")) {
    usbHeight = std::max(0, std::atoi(envUsbH));
  }
  if (const char* envUsbFps = std::getenv("USB_FPS")) {
    usbFps = std::max(0, std::atoi(envUsbFps));
  }
  if (const char* envCvThreads = std::getenv("CV_THREADS")) {
    cvThreads = std::max(1, std::atoi(envCvThreads));
  }

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--offscreen") {
      show = 0;
    } else if (arg == "--cv-threads" && i + 1 < argc) {
      cvThreads = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--window-x" && i + 1 < argc) {
      winX = std::atoi(argv[++i]);
    } else if (arg == "--window-y" && i + 1 < argc) {
      winY = std::atoi(argv[++i]);
    } else if (arg == "--window-w" && i + 1 < argc) {
      winW = std::max(320, std::atoi(argv[++i]));
    } else if (arg == "--window-h" && i + 1 < argc) {
      winH = std::max(200, std::atoi(argv[++i]));
    } else if (arg == "--fullscreen") {
      fullscreen = true;
    } else if (arg == "--no-fullscreen") {
      fullscreen = false;
    } else if ((arg == "--crop-left" || arg == "--shift" || arg == "-shift") && i + 1 < argc) {
      cropLeft = std::atoi(argv[++i]);
      if (cropLeft < 0) {
        cropLeft = 0;
      }
      if (cropLeft >= kImageWidth) {
        cropLeft = kImageWidth - 1;
      }
    } else if (arg == "--no-npu") {
      enableNpu = false;
    } else if (arg == "--no-ocr") {
      enableOcr = false;
    } else if (arg == "--no-hud") {
      drawHud = false;
    } else if (arg == "--quality-resize") {
      fastResize = false;
    } else if (arg == "--show-media-preview") {
      showMediaPreview = true;
    } else if (arg == "--no-media-preview") {
      showMediaPreview = false;
    } else if (arg == "--media-preview-size" && i + 1 < argc) {
      mediaPreviewSize = std::max(120, std::min(320, std::atoi(argv[++i])));
    } else if (arg == "--no-button-switch") {
      enableButtonSwitch = false;
    } else if (arg == "--button-dev" && i + 1 < argc) {
      buttonDev = argv[++i];
    } else if (arg == "--button-code" && i + 1 < argc) {
      buttonCode = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--button-debounce-ms" && i + 1 < argc) {
      buttonDebounceMs = std::max(50, std::atoi(argv[++i]));
    } else if (arg == "--usb-enable") {
      enableUsbCamera = true;
    } else if (arg == "--no-usb" || arg == "--no-usb-camera") {
      enableUsbCamera = false;
    } else if (arg == "--usb-dev" && i + 1 < argc) {
      usbDev = argv[++i];
      enableUsbCamera = true;
    } else if (arg == "--usb-index" && i + 1 < argc) {
      usbIndex = std::max(0, std::atoi(argv[++i]));
      enableUsbCamera = true;
    } else if (arg == "--usb-w" && i + 1 < argc) {
      usbWidth = std::max(0, std::atoi(argv[++i]));
      enableUsbCamera = true;
    } else if (arg == "--usb-h" && i + 1 < argc) {
      usbHeight = std::max(0, std::atoi(argv[++i]));
      enableUsbCamera = true;
    } else if (arg == "--usb-fps" && i + 1 < argc) {
      usbFps = std::max(0, std::atoi(argv[++i]));
      enableUsbCamera = true;
    } else if (arg == "--violation") {
      enableViolation = true;
    } else if (arg == "--no-violation") {
      enableViolation = false;
    } else if (arg == "--red-light-violation") {
      enableRedLightViolation = true;
    } else if (arg == "--no-red-light-violation") {
      enableRedLightViolation = false;
    } else if (arg == "--wrong-way-violation") {
      enableWrongWayViolation = true;
    } else if (arg == "--no-wrong-way-violation") {
      enableWrongWayViolation = false;
    } else if (arg == "--red-stop-line" && i + 1 < argc) {
      if (!TrafficViolationEngine::parseNormRect(argv[++i], &redStopLine)) {
        std::cerr << "[WARN] invalid --red-stop-line, use x1,y1,x2,y2 in [0,1]" << std::endl;
      }
    } else if (arg == "--red-intersection-roi" && i + 1 < argc) {
      if (!TrafficViolationEngine::parseNormRect(argv[++i], &redIntersectionRoi)) {
        std::cerr << "[WARN] invalid --red-intersection-roi, use x1,y1,x2,y2 in [0,1]" << std::endl;
      }
    } else if (arg == "--red-direction" && i + 1 < argc) {
      redDirection = argv[++i];
      std::transform(redDirection.begin(), redDirection.end(), redDirection.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (redDirection != "up" && redDirection != "down") {
        std::cerr << "[WARN] invalid --red-direction, use up/down. fallback=down" << std::endl;
        redDirection = "down";
      }
    } else if (arg == "--wrong-way-allowed-dir" && i + 1 < argc) {
      if (!TrafficViolationEngine::parseVec2(argv[++i], &wrongWayAllowedDirection)) {
        std::cerr << "[WARN] invalid --wrong-way-allowed-dir, use dx,dy" << std::endl;
      }
    } else if (arg == "--wrong-way-move-thres" && i + 1 < argc) {
      wrongWayMoveThres = std::max(1.0F, static_cast<float>(std::atof(argv[++i])));
    } else if (arg == "--wrong-way-min-cosine" && i + 1 < argc) {
      wrongWayMinCosine = static_cast<float>(std::atof(argv[++i]));
      wrongWayMinCosine = std::max(-1.0F, std::min(1.0F, wrongWayMinCosine));
    } else if (arg == "--violation-track-iou" && i + 1 < argc) {
      violationTrackIou = std::max(0.05F, std::min(0.95F, static_cast<float>(std::atof(argv[++i]))));
    } else if (arg == "--violation-track-max-age" && i + 1 < argc) {
      violationTrackMaxAge = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--violation-track-min-conf" && i + 1 < argc) {
      violationTrackMinConf = std::max(0.01F, std::min(0.95F, static_cast<float>(std::atof(argv[++i]))));
    } else if (arg == "--violation-overlay-frames" && i + 1 < argc) {
      violationOverlayFrames = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--npu-model" && i + 1 < argc) {
      npuModel = argv[++i];
    } else if (arg == "--ocr-model" && i + 1 < argc) {
      ocrModel = argv[++i];
    } else if (arg == "--ocr-charset" && i + 1 < argc) {
      ocrCharset = argv[++i];
    } else if (arg == "--npu-every" && i + 1 < argc) {
      npuEvery = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--ocr-every" && i + 1 < argc) {
      ocrEvery = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--ocr-draw-every" && i + 1 < argc) {
      ocrDrawEvery = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--npu-conf" && i + 1 < argc) {
      npuConf = std::max(0.01F, std::min(0.95F, static_cast<float>(std::atof(argv[++i]))));
    } else if (arg == "--npu-nms" && i + 1 < argc) {
      npuNms = std::max(0.05F, std::min(0.95F, static_cast<float>(std::atof(argv[++i]))));
    } else if (arg == "--ocr-plate-conf" && i + 1 < argc) {
      ocrPlateConf = std::max(0.01F, std::min(0.95F, static_cast<float>(std::atof(argv[++i]))));
    } else if (arg == "--ocr-max-plates" && i + 1 < argc) {
      ocrMaxPlates = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--display-every" && i + 1 < argc) {
      displayEvery = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--frame-gap-us" && i + 1 < argc) {
      frameGapUs = std::max(0, std::atoi(argv[++i]));
    } else if ((arg == "--line-gap-us" || arg == "--line-gap" || arg == "-gap") && i + 1 < argc) {
      lineGapUs = std::max(0, std::atoi(argv[++i]));
    } else if (arg == "--net-url" && i + 1 < argc) {
      mediaUrl = argv[++i];
    } else if (arg == "--font" && i + 1 < argc) {
      fontPath = argv[++i];
    }
  }

  cv::setNumThreads(cvThreads);
  std::cout << "[INFO] OpenCV threads: " << cvThreads << std::endl;

  init_utf8_renderer(fontPath);

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  PcieGrabber pcie;
  MediaGrabber media;
  UsbCameraGrabber usbCam;
  const bool mediaConfigured = !mediaUrl.empty();
  if (mediaConfigured) {
    std::cout << "[INFO] SD(media) source configured: " << mediaUrl << std::endl;
  } else {
    std::cout << "[WARN] SD(media) source not set. Use --net-url <path/url>" << std::endl;
  }
  const std::string usbFallbackDev = "/dev/video" + std::to_string(usbIndex);
  if (usbDev.empty() && std::filesystem::exists(usbFallbackDev)) {
    usbDev = usbFallbackDev;
  }
  const bool usbConfigured = enableUsbCamera && (!usbDev.empty() || std::filesystem::exists(usbFallbackDev));
  if (usbConfigured) {
    std::cout << "[INFO] USB camera source configured: dev="
              << (usbDev.empty() ? usbFallbackDev : usbDev)
              << " index=" << usbIndex
              << " req=" << usbWidth << "x" << usbHeight << "@" << usbFps
              << std::endl;
  } else {
    std::cout << "[WARN] USB camera source not set/found. "
              << "Use --usb-dev /dev/videoX or --usb-index N" << std::endl;
  }

  bool pcieRunning = false;
  bool mediaRunning = false;
  bool usbRunning = false;
  double pcieReadFps = 0.0;
  double mediaReadFps = 0.0;
  double usbReadFps = 0.0;
  uint64_t lastFrameId = 0;

  auto startPcie = [&]() -> bool {
    if (pcieRunning) {
      return true;
    }
    if (!pcie.start(kDriverPath, lineGapUs)) {
      std::cout << "[ERROR] failed to start PCIe source" << std::endl;
      return false;
    }
    pcieRunning = true;
    pcieReadFps = 0.0;
    lastFrameId = 0;
    std::cout << "[INFO] PCIe source started" << std::endl;
    return true;
  };

  auto stopPcie = [&]() {
    if (!pcieRunning) {
      return;
    }
    pcie.stop();
    pcieRunning = false;
    pcieReadFps = 0.0;
    std::cout << "[INFO] PCIe source stopped" << std::endl;
  };

  auto startMedia = [&]() -> bool {
    if (!mediaConfigured) {
      return false;
    }
    if (mediaRunning) {
      return true;
    }
    if (!media.start(mediaUrl)) {
      std::cout << "[WARN] failed to start SD(media) source: " << mediaUrl << std::endl;
      return false;
    }
    mediaRunning = true;
    mediaReadFps = 0.0;
    std::cout << "[INFO] SD(media) source started" << std::endl;
    return true;
  };

  auto stopMedia = [&]() {
    if (!mediaRunning) {
      return;
    }
    media.stop();
    mediaRunning = false;
    mediaReadFps = 0.0;
    std::cout << "[INFO] SD(media) source stopped" << std::endl;
  };

  auto startUsb = [&]() -> bool {
    if (!usbConfigured) {
      return false;
    }
    if (usbRunning) {
      return true;
    }
    const std::string dev = usbDev.empty() ? ("/dev/video" + std::to_string(usbIndex)) : usbDev;
    if (!usbCam.start(dev, usbIndex, usbWidth, usbHeight, usbFps)) {
      std::cout << "[WARN] failed to start USB camera source: dev=" << dev
                << " index=" << usbIndex << std::endl;
      return false;
    }
    usbRunning = true;
    usbReadFps = 0.0;
    std::cout << "[INFO] USB camera source started: dev=" << dev << std::endl;
    return true;
  };

  auto stopUsb = [&]() {
    if (!usbRunning) {
      return;
    }
    usbCam.stop();
    usbRunning = false;
    usbReadFps = 0.0;
    std::cout << "[INFO] USB camera source stopped" << std::endl;
  };

  if (!startPcie()) {
    return 1;
  }

  std::vector<std::unique_ptr<ButtonEventReader>> buttonReaders;
  bool buttonOk = false;
  enum class ActiveSource { kPcie = 0, kMedia = 1, kUsbCam = 2 };
  ActiveSource activeSource = ActiveSource::kPcie;
  if (enableButtonSwitch) {
    std::vector<std::string> buttonCandidates;
    buttonCandidates.push_back(buttonDev);
    auto addCandidate = [&](const std::string& d) {
      if (std::find(buttonCandidates.begin(), buttonCandidates.end(), d) == buttonCandidates.end()) {
        buttonCandidates.push_back(d);
      }
    };
    const std::string adcByPath = "/dev/input/by-path/platform-adc-keys-event";
    const std::string pwrByPath = "/dev/input/by-path/platform-fdd40000.i2c-platform-rk805-pwrkey-event";
    if (std::filesystem::exists(adcByPath)) {
      addCandidate(adcByPath);
    } else {
      addCandidate("/dev/input/event3");
    }
    if (std::filesystem::exists(pwrByPath)) {
      addCandidate(pwrByPath);
    } else {
      addCandidate("/dev/input/event1");
    }

    std::vector<std::string> openedButtonNodes;
    for (const auto& dev : buttonCandidates) {
      std::error_code ec;
      const std::string canonicalDev =
          std::filesystem::weakly_canonical(std::filesystem::path(dev), ec).string();
      const std::string dedupKey = ec ? dev : canonicalDev;
      if (std::find(openedButtonNodes.begin(), openedButtonNodes.end(), dedupKey) != openedButtonNodes.end()) {
        continue;
      }
      auto reader = std::make_unique<ButtonEventReader>();
      if (reader->start(dev, buttonCode, buttonDebounceMs)) {
        std::cout << "[INFO] button reader attached: dev=" << dev
                  << " key_code=" << buttonCode << std::endl;
        openedButtonNodes.push_back(dedupKey);
        buttonReaders.push_back(std::move(reader));
      }
    }
    buttonOk = !buttonReaders.empty();
    if (buttonOk) {
      std::cout << "[INFO] button switch enabled: readers=" << buttonReaders.size()
                << " key_code=" << buttonCode
                << " debounce_ms=" << buttonDebounceMs << std::endl;
    } else {
      std::cout << "[WARN] button switch disabled (open failed): " << buttonDev
                << " err=" << std::strerror(errno) << std::endl;
    }
  }

  TrafficViolationEngine::Config violationCfg;
  violationCfg.enabled = enableViolation;
  violationCfg.red_enabled = enableRedLightViolation;
  violationCfg.wrong_way_enabled = enableWrongWayViolation;
  violationCfg.track_iou_thresh = violationTrackIou;
  violationCfg.track_max_age = violationTrackMaxAge;
  violationCfg.track_min_conf = violationTrackMinConf;
  violationCfg.stop_line = redStopLine;
  violationCfg.intersection_roi = redIntersectionRoi;
  violationCfg.move_direction_down = (redDirection != "up");
  violationCfg.wrong_way_allowed_direction = wrongWayAllowedDirection;
  violationCfg.wrong_way_movement_threshold = wrongWayMoveThres;
  violationCfg.wrong_way_min_cosine = wrongWayMinCosine;
  TrafficViolationEngine violationEngine(violationCfg);

  std::cout << "[INFO] violation rule: enable=" << (violationCfg.enabled ? 1 : 0)
            << " red=" << (violationCfg.red_enabled ? 1 : 0)
            << " wrong_way=" << (violationCfg.wrong_way_enabled ? 1 : 0)
            << " stop_line=" << violationCfg.stop_line[0] << "," << violationCfg.stop_line[1]
            << "," << violationCfg.stop_line[2] << "," << violationCfg.stop_line[3]
            << " direction=" << (violationCfg.move_direction_down ? "down" : "up")
            << std::endl;

  AsyncNpuInfer npu;
  bool npuOk = false;
  if (enableNpu) {
    npu.setThresholds(npuConf, npuNms);
    if (npuModel.empty()) {
      npuModel = findDefaultModel();
    }
    if (enableOcr) {
      if (ocrModel.empty()) {
        ocrModel = findDefaultOcrModel();
      }
      if (ocrCharset.empty()) {
        ocrCharset = findDefaultCharset();
      }
      if (!ocrModel.empty() && !ocrCharset.empty()) {
        npu.configureOcr(ocrModel, ocrCharset, ocrEvery, ocrPlateConf, ocrMaxPlates);
      } else {
        std::cout << "[WARN] OCR disabled (model/charset missing). "
                  << "Use --ocr-model and --ocr-charset." << std::endl;
      }
    }
    if (!npuModel.empty()) {
      npuOk = npu.start(npuModel);
      if (npuOk) {
        std::cout << "[INFO] NPU model: " << npuModel
                  << " conf=" << npuConf << " nms=" << npuNms << std::endl;
        if (enableOcr && npu.ocrEnabled()) {
          std::cout << "[INFO] OCR mode: on-demand + every " << ocrEvery << " NPU frames" << std::endl;
        }
      }
    }
    if (!npuOk) {
      std::cout << "[WARN] NPU disabled (model not found or init failed)" << std::endl;
    }
  }

  if (show) {
    const char* envDisplay = std::getenv("DISPLAY");
    const char* envXauth = std::getenv("XAUTHORITY");
    const char* envQpa = std::getenv("QT_QPA_PLATFORM");
    std::cout << "[INFO] GUI mode on"
              << " DISPLAY=" << (envDisplay ? envDisplay : "(null)")
              << " XAUTHORITY=" << (envXauth ? envXauth : "(null)")
              << " QT_QPA_PLATFORM=" << (envQpa ? envQpa : "(null)")
              << " window=(" << winX << "," << winY << "," << winW << "x" << winH << ")"
              << " fullscreen=" << (fullscreen ? 1 : 0)
              << std::endl;
    cv::namedWindow("pcie_preview_npu_async", cv::WINDOW_NORMAL);
    cv::moveWindow("pcie_preview_npu_async", winX, winY);
    cv::resizeWindow("pcie_preview_npu_async", winW, winH);
    if (fullscreen) {
      cv::setWindowProperty("pcie_preview_npu_async",
                            cv::WND_PROP_FULLSCREEN,
                            cv::WINDOW_FULLSCREEN);
    }
  }
  if (frameGapUs > 0) {
    std::cout << "[INFO] frame gap enabled: " << frameGapUs << " us" << std::endl;
  }
  if (lineGapUs > 0) {
    std::cout << "[INFO] line gap enabled: " << lineGapUs << " us" << std::endl;
  }

  int fpsCount = 0;
  int npuSubmitCnt = 0;
  int ocrDrawCnt = 0;
  int displayCnt = 0;
  int redViolationTotal = 0;
  int wrongWayViolationTotal = 0;
  double mainFps = 0.0;
  double npuInferFps = 0.0;
  double npuSubmitFps = 0.0;
  uint64_t lastNpuInferCount = npu.inferred();
  uint64_t lastNpuSubmitCount = npu.submitted();
  uint64_t lastRuleInferCount = 0;
  auto t0 = std::chrono::steady_clock::now();
  const int previewSize = std::max(120, std::min(320, mediaPreviewSize));
  const cv::Rect mediaPreviewRoi(kImageWidth - previewSize - 10, 10, previewSize, previewSize);
  struct OverlayViolation {
    int track_id{0};
    std::string name;
    cv::Rect box;
    int ttl{0};
  };
  std::vector<OverlayViolation> overlayViolations;
  auto shouldExitByKey = [&]() -> bool {
    if (!show) {
      return false;
    }
    int key = cv::waitKey(1);
    return (key == 'q' || key == 'Q' || key == 27);
  };
  auto sourceName = [&](ActiveSource s) -> const char* {
    if (s == ActiveSource::kMedia) {
      return "SD(media)";
    }
    if (s == ActiveSource::kUsbCam) {
      return "USB(camera)";
    }
    return "PCIe";
  };
  auto sourceConfigured = [&](ActiveSource s) -> bool {
    if (s == ActiveSource::kMedia) {
      return mediaConfigured;
    }
    if (s == ActiveSource::kUsbCam) {
      return usbConfigured;
    }
    return true;
  };
  auto activateSource = [&](ActiveSource target) -> bool {
    if (target == ActiveSource::kPcie) {
      stopMedia();
      stopUsb();
      if (!startPcie()) {
        return false;
      }
      activeSource = ActiveSource::kPcie;
      return true;
    }
    if (target == ActiveSource::kMedia) {
      stopPcie();
      stopUsb();
      if (!startMedia()) {
        if (!startPcie()) {
          return false;
        }
        activeSource = ActiveSource::kPcie;
        return false;
      }
      activeSource = ActiveSource::kMedia;
      return true;
    }
    stopPcie();
    stopMedia();
    if (!startUsb()) {
      if (!startPcie()) {
        return false;
      }
      activeSource = ActiveSource::kPcie;
      return false;
    }
    activeSource = ActiveSource::kUsbCam;
    return true;
  };
  auto cycleSourceByKey = [&](int pressedCode) {
    const std::array<ActiveSource, 3> order = {
        ActiveSource::kPcie, ActiveSource::kMedia, ActiveSource::kUsbCam};
    int cur = 0;
    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
      if (order[static_cast<size_t>(i)] == activeSource) {
        cur = i;
        break;
      }
    }

    for (int step = 1; step <= static_cast<int>(order.size()); ++step) {
      ActiveSource cand = order[static_cast<size_t>((cur + step) % static_cast<int>(order.size()))];
      if (!sourceConfigured(cand)) {
        continue;
      }
      if (activateSource(cand)) {
        std::cout << "[INFO] source toggled by key(code=" << pressedCode << "): "
                  << sourceName(activeSource) << std::endl;
        return;
      }
    }
    std::cout << "[WARN] key pressed(code=" << pressedCode
              << ") but no valid next source, stay on " << sourceName(activeSource)
              << std::endl;
  };

  while (!g_stop) {
    int pressedCode = -1;
    bool keyToggled = false;
    if (buttonOk) {
      for (const auto& reader : buttonReaders) {
        if (reader && reader->pollToggle(&pressedCode)) {
          keyToggled = true;
          break;
        }
      }
    }
    if (keyToggled) {
      cycleSourceByKey(pressedCode);
    }

    const bool useMediaNow = (activeSource == ActiveSource::kMedia);
    const bool useUsbNow = (activeSource == ActiveSource::kUsbCam);
    bool mediaSelectedButUnavailable = false;
    bool usbSelectedButUnavailable = false;
    cv::Mat activeFrame;
    if (useMediaNow) {
      if (!mediaRunning && !startMedia()) {
        std::cout << "[WARN] SD(media) source unavailable, fallback to PCIe" << std::endl;
        activeSource = ActiveSource::kPcie;
        if (!startPcie()) {
          break;
        }
        continue;
      }
      cv::Mat mediaFrame;
      if (!media.getLatest(mediaFrame) || mediaFrame.empty()) {
        mediaSelectedButUnavailable = true;
        if (shouldExitByKey()) {
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      mediaReadFps = media.fps();
      pcieReadFps = 0.0;
      usbReadFps = 0.0;
      cv::resize(mediaFrame, activeFrame, cv::Size(kImageWidth, kImageHeight), 0, 0,
                 fastResize ? cv::INTER_NEAREST : cv::INTER_LINEAR);
    } else if (useUsbNow) {
      if (!usbRunning && !startUsb()) {
        std::cout << "[WARN] USB(camera) source unavailable, fallback to PCIe" << std::endl;
        activeSource = ActiveSource::kPcie;
        if (!startPcie()) {
          break;
        }
        continue;
      }
      cv::Mat usbFrame;
      if (!usbCam.getLatest(usbFrame) || usbFrame.empty()) {
        usbSelectedButUnavailable = true;
        if (shouldExitByKey()) {
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      usbReadFps = usbCam.fps();
      pcieReadFps = 0.0;
      mediaReadFps = 0.0;
      cv::resize(usbFrame, activeFrame, cv::Size(kImageWidth, kImageHeight), 0, 0,
                 fastResize ? cv::INTER_NEAREST : cv::INTER_LINEAR);
    } else {
      if (!pcieRunning && !startPcie()) {
        break;
      }
      cv::Mat pcieFrame;
      uint64_t frameId = 0;
      if (!pcie.getLatest(pcieFrame, &frameId)) {
        if (!pcie.isRunning()) {
          pcieRunning = false;
          std::cout << "[WARN] PCIe source stopped unexpectedly, restarting..." << std::endl;
          if (!startPcie()) {
            break;
          }
        }
        if (shouldExitByKey()) {
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      if (frameId == lastFrameId) {
        if (shouldExitByKey()) {
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      lastFrameId = frameId;
      pcieReadFps = pcie.fps();
      mediaReadFps = 0.0;
      usbReadFps = 0.0;
      pcieFrame.copyTo(activeFrame);
    }

    cv::Mat npuInput = activeFrame;
    if (cropLeft > 0 && cropLeft < kImageWidth) {
      npuInput = activeFrame(cv::Rect(cropLeft, 0, kImageWidth - cropLeft, kImageHeight));
    }

    if (npuOk) {
      ++npuSubmitCnt;
      if (npuSubmitCnt >= npuEvery) {
        npu.submit(npuInput);
        npuSubmitCnt = 0;
      }
    }

    cv::Mat img;
    activeFrame.copyTo(img);

    if (showMediaPreview) {
      cv::Mat previewTile = img(mediaPreviewRoi);
      previewTile.setTo(cv::Scalar(18, 18, 18));
      cv::rectangle(img, mediaPreviewRoi, cv::Scalar(70, 70, 70), 2);
    }

    cv::Mat pipelineView = img;
    if (cropLeft > 0 && cropLeft < kImageWidth) {
      pipelineView = img(cv::Rect(cropLeft, 0, kImageWidth - cropLeft, kImageHeight));
    }
    cv::Mat* drawCanvas = &pipelineView;

    const bool renderNow = show && ((++displayCnt >= displayEvery) || displayEvery <= 1);
    if (renderNow) {
      displayCnt = 0;
    }

    ztu::nn::object_detect_result_list detections;
    detections.results.clear();
    detections.count = 0;
    bool hasDetections = false;
    if (npuOk) {
      const uint64_t inferNow = npu.inferred();
      if (inferNow != lastRuleInferCount) {
        if (npu.getLatestDetections(detections)) {
          hasDetections = true;
        }
        lastRuleInferCount = inferNow;

        if (violationCfg.enabled) {
          const auto newViolationEvents =
              violationEngine.update(detections, activeFrame.cols, activeFrame.rows);
          for (const auto& ev : newViolationEvents) {
            if (ev.name == "red_light_running") {
              ++redViolationTotal;
            } else if (ev.name == "wrong_way") {
              ++wrongWayViolationTotal;
            }
            std::cout << "[VIOLATION] " << ev.name << " track=" << ev.track_id
                      << " box=(" << ev.box.x << "," << ev.box.y << ","
                      << ev.box.width << "x" << ev.box.height << ")" << std::endl;

            bool merged = false;
            for (auto& ov : overlayViolations) {
              if (ov.track_id == ev.track_id && ov.name == ev.name) {
                ov.box = ev.box;
                ov.ttl = violationOverlayFrames;
                merged = true;
                break;
              }
            }
            if (!merged) {
              overlayViolations.push_back({ev.track_id, ev.name, ev.box, violationOverlayFrames});
            }
          }
        }
      }

      if (drawHud && renderNow) {
        if (!hasDetections && npu.getLatestDetections(detections)) {
          hasDetections = true;
        }
        if (hasDetections) {
          ztu::cv::draw_detections(*drawCanvas, detections, kClasses, kClassColors);
        }
      }

      ++ocrDrawCnt;
      if (drawHud && renderNow && ocrDrawCnt >= ocrDrawEvery) {
        ocrDrawCnt = 0;
        std::vector<PlateOcrResult> plate_ocr;
        if (npu.getLatestPlateOcr(plate_ocr)) {
          for (const auto& p : plate_ocr) {
            const int tx = std::max(0, p.box.x);
            const int ty = std::min(drawCanvas->rows - 4, p.box.y + p.box.height + 20);
            std::string show_text = p.text;
            if (!g_ft2_ready && has_non_ascii(show_text)) {
              show_text = plate_text_ascii_fallback(show_text);
            }
            std::string title = kZhPlate;
            if (!p.plate_color_zh.empty()) {
              std::string plate_color_show = p.plate_color_zh;
              if (plate_color_show == kZhBlue) {
                plate_color_show = kZhYellow;
              } else if (plate_color_show == kZhYellow) {
                plate_color_show = kZhBlue;
              }
              title += " " + plate_color_show;
            }
            std::string label_text = title + " " + show_text;
            if (!g_ft2_ready && has_non_ascii(label_text)) {
              label_text = plate_text_ascii_fallback(label_text);
            }
            drawLabel(*drawCanvas,
                      label_text,
                      cv::Point(tx, ty),
                      cv::Scalar(255, 255, 255),
                      cv::Scalar(180, 60, 180),
                      0.58, 1, 0.38);
          }
        }
      }
    }

    for (auto& ov : overlayViolations) {
      if (ov.ttl > 0) {
        --ov.ttl;
      }
    }
    overlayViolations.erase(
        std::remove_if(overlayViolations.begin(), overlayViolations.end(),
                       [](const OverlayViolation& ov) { return ov.ttl <= 0; }),
        overlayViolations.end());

    if (drawHud && renderNow) {
      drawLabel(*drawCanvas,
                useMediaNow ? "SRC SD(media)" : (useUsbNow ? "SRC USB(camera)" : "SRC PCIe"),
                cv::Point(14, 22),
                cv::Scalar(255, 255, 255),
                useMediaNow ? cv::Scalar(170, 90, 40) :
                (useUsbNow ? cv::Scalar(120, 120, 40) : cv::Scalar(40, 170, 170)),
                0.60, 1, 0.34);
      drawLabel(*drawCanvas,
                cv::format("SRC %.1f fps", useMediaNow ? mediaReadFps : (useUsbNow ? usbReadFps : pcieReadFps)),
                cv::Point(14, 50),
                cv::Scalar(255, 255, 255),
                cv::Scalar(40, 170, 170),
                0.66, 1, 0.34);
      drawLabel(*drawCanvas,
                cv::format("MAIN %.1f fps", mainFps),
                cv::Point(14, 78),
                cv::Scalar(255, 255, 255),
                cv::Scalar(40, 170, 170),
                0.62, 1, 0.34);
      if (npuOk) {
        drawLabel(*drawCanvas,
                  cv::format("NPU infer %.1f fps", npuInferFps),
                  cv::Point(14, 106),
                  cv::Scalar(255, 255, 255),
                  cv::Scalar(40, 120, 40),
                  0.62, 1, 0.34);
        drawLabel(*drawCanvas,
                  cv::format("NPU submit %.1f fps", npuSubmitFps),
                  cv::Point(14, 134),
                  cv::Scalar(255, 255, 255),
                  cv::Scalar(40, 95, 95),
                  0.58, 1, 0.34);
      } else if (enableNpu) {
        drawLabel(*drawCanvas,
                  "NPU not ready",
                  cv::Point(14, 106),
                  cv::Scalar(255, 255, 255),
                  cv::Scalar(60, 60, 160),
                  0.58, 1, 0.34);
      }
      if (mediaSelectedButUnavailable) {
        drawLabel(*drawCanvas,
                  "SD selected, waiting frame...",
                  cv::Point(14, 218),
                  cv::Scalar(255, 255, 255),
                  cv::Scalar(60, 80, 180),
                  0.52, 1, 0.32);
      }
      if (usbSelectedButUnavailable) {
        drawLabel(*drawCanvas,
                  "USB camera selected, waiting frame...",
                  cv::Point(14, 246),
                  cv::Scalar(255, 255, 255),
                  cv::Scalar(90, 90, 120),
                  0.52, 1, 0.32);
      }
      if (showMediaPreview) {
        drawLabel(*drawCanvas,
                  "Preview disabled in exclusive mode",
                  cv::Point(mediaPreviewRoi.x + 8, mediaPreviewRoi.y + 24),
                  cv::Scalar(255, 255, 255),
                  cv::Scalar(30, 110, 150),
                  0.55, 1, 0.30);
      }

      if (violationCfg.enabled) {
        const std::string sig = violationEngine.signalState();
        drawLabel(*drawCanvas,
                  cv::format("Signal: %s", sig.c_str()),
                  cv::Point(14, 162),
                  cv::Scalar(255, 255, 255),
                  sig == "red" ? cv::Scalar(40, 40, 200) :
                  (sig == "green" ? cv::Scalar(40, 150, 40) : cv::Scalar(90, 90, 90)),
                  0.55, 1, 0.34);
        drawLabel(*drawCanvas,
                  cv::format("Violation R:%d W:%d", redViolationTotal, wrongWayViolationTotal),
                  cv::Point(14, 190),
                  cv::Scalar(255, 255, 255),
                  cv::Scalar(120, 60, 170),
                  0.55, 1, 0.34);
      }
    }

    if (drawHud && renderNow && violationCfg.enabled) {
      const int cropShift = (cropLeft > 0 && cropLeft < kImageWidth) ? cropLeft : 0;
      for (const auto& ov : overlayViolations) {
        cv::Rect drawRect = ov.box;
        drawRect.x -= cropShift;
        if (drawRect.width <= 0 || drawRect.height <= 0) {
          continue;
        }
        if (drawRect.x >= drawCanvas->cols || drawRect.y >= drawCanvas->rows) {
          continue;
        }
        int x1 = std::max(0, drawRect.x);
        int y1 = std::max(0, drawRect.y);
        int x2 = std::min(drawCanvas->cols - 1, drawRect.x + drawRect.width);
        int y2 = std::min(drawCanvas->rows - 1, drawRect.y + drawRect.height);
        if (x2 <= x1 || y2 <= y1) {
          continue;
        }
        cv::Rect clipped(x1, y1, x2 - x1, y2 - y1);
        cv::rectangle(*drawCanvas, clipped, cv::Scalar(220, 0, 220), 3);
        drawLabel(*drawCanvas,
                  ov.name,
                  cv::Point(clipped.x, std::max(22, clipped.y)),
                  cv::Scalar(255, 255, 255),
                  cv::Scalar(160, 50, 160),
                  0.55, 1, 0.34);
      }
    }

    fpsCount++;
    auto now = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(now - t0).count();
    if (sec >= 1.0) {
      mainFps = fpsCount / sec;
      if (npuOk) {
        uint64_t nowNpuInfer = npu.inferred();
        uint64_t nowNpuSubmit = npu.submitted();
        npuInferFps = static_cast<double>(nowNpuInfer - lastNpuInferCount) / sec;
        npuSubmitFps = static_cast<double>(nowNpuSubmit - lastNpuSubmitCount) / sec;
        lastNpuInferCount = nowNpuInfer;
        lastNpuSubmitCount = nowNpuSubmit;
      } else {
        npuInferFps = 0.0;
        npuSubmitFps = 0.0;
      }
      const double srcReadFps = useMediaNow ? mediaReadFps : (useUsbNow ? usbReadFps : pcieReadFps);
      const char* srcShort = useMediaNow ? "SD" : (useUsbNow ? "USB" : "PCIe");
      std::printf("\rSRC:%s | SRC FPS: %.2f | MAIN FPS: %.2f | NPU submit: %.2f | NPU infer: %.2f | NPU det:%d | OCR:%d | VIOL R:%d W:%d Sig:%s | NPU drop:%llu",
                  srcShort, srcReadFps, mainFps, npuSubmitFps, npuInferFps,
                  npu.latestDetCount(), npu.latestOcrCount(),
                  redViolationTotal, wrongWayViolationTotal, violationEngine.signalState().c_str(),
                  static_cast<unsigned long long>(npu.dropped()));
      std::fflush(stdout);
      fpsCount = 0;
      t0 = now;
    }

    if (frameGapUs > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(frameGapUs));
    }

    if (show && renderNow) {
      cv::imshow("pcie_preview_npu_async", *drawCanvas);
      int key = cv::waitKey(1);
      if (key == 'q' || key == 'Q' || key == 27) {
        break;
      }
    }
  }

  std::puts("\nExit preview.");
  if (show) {
    cv::destroyAllWindows();
  }

  npu.stop();
  stopMedia();
  stopUsb();
  stopPcie();
  return 0;
}
