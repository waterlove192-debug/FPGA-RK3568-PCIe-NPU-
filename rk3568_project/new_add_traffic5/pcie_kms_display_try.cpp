#include <opencv2/opencv.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>

namespace {
constexpr const char* kDriverPath = "/dev/pango_pci_driver";
constexpr int kImageWidth = 1280;
constexpr int kImageHeight = 720;
constexpr int kLineBytes = kImageWidth * 2;  // RGB565
constexpr int kFrameBytes = kLineBytes * kImageHeight;
constexpr int kDmaPacketSize = 4096;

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

std::string default_pipeline() {
  return "appsrc is-live=true do-timestamp=true format=time block=false "
         "! queue leaky=downstream max-size-buffers=2 "
         "! videoconvert "
         "! video/x-raw,format=NV12 "
         "! kmssink sync=false";
}
}  // namespace

int main(int argc, char** argv) {
  std::string pipeline = default_pipeline();
  int outW = kImageWidth;
  int outH = kImageHeight;
  int targetFps = 30;
  bool drawFps = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--pipeline" && i + 1 < argc) {
      pipeline = argv[++i];
    } else if (arg == "--out-w" && i + 1 < argc) {
      outW = std::max(320, std::atoi(argv[++i]));
    } else if (arg == "--out-h" && i + 1 < argc) {
      outH = std::max(200, std::atoi(argv[++i]));
    } else if (arg == "--fps" && i + 1 < argc) {
      targetFps = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--draw-fps") {
      drawFps = true;
    }
  }

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  int fd = open(kDriverPath, O_RDWR);
  if (fd < 0) {
    std::perror("open /dev/pango_pci_driver failed");
    return 1;
  }

  std::cout << "[INFO] KMS pipeline: " << pipeline << std::endl;
  cv::VideoWriter writer;
  if (!writer.open(pipeline, cv::CAP_GSTREAMER, 0, static_cast<double>(targetFps),
                   cv::Size(outW, outH), true)) {
    std::cerr << "[ERR] open gstreamer writer failed" << std::endl;
    close(fd);
    return 2;
  }

  DmaOperation dma{};
  dma.current_len = kLineBytes;
  dma.offset_addr = 0;

  std::array<uint8_t, kFrameBytes> frame565{};
  std::array<uint8_t, kImageWidth * kImageHeight * 3> frameBgr{};
  cv::Mat img(kImageHeight, kImageWidth, CV_8UC3, frameBgr.data());
  cv::Mat out;

  int fpsCount = 0;
  double curFps = 0.0;
  auto t0 = std::chrono::steady_clock::now();

  while (!g_stop) {
    if (ioctl(fd, PCI_MAP_ADDR_CMD, &dma) < 0) {
      std::perror("ioctl PCI_MAP_ADDR_CMD failed");
      break;
    }

    bool ok = true;
    for (int i = 0; i < kImageHeight; ++i) {
      std::memset(dma.data.read_buf.data(), 0, dma.data.read_buf.size());
      if (ioctl(fd, PCI_DMA_WRITE_CMD, &dma) < 0) {
        std::perror("ioctl PCI_DMA_WRITE_CMD failed");
        ok = false;
        break;
      }
      if (ioctl(fd, PCI_READ_FROM_KERNEL_CMD, &dma) < 0) {
        std::perror("ioctl PCI_READ_FROM_KERNEL_CMD failed");
        ok = false;
        break;
      }
      std::memcpy(frame565.data() + i * kLineBytes, dma.data.read_buf.data(), kLineBytes);
    }

    if (ioctl(fd, PCI_UMAP_ADDR_CMD, &dma) < 0) {
      std::perror("ioctl PCI_UMAP_ADDR_CMD failed");
      ok = false;
    }
    if (!ok) {
      break;
    }

    rgb565_to_bgr(frame565.data(), frameBgr.data(),
                  static_cast<size_t>(kImageWidth) * kImageHeight);

    if (outW != kImageWidth || outH != kImageHeight) {
      cv::resize(img, out, cv::Size(outW, outH), 0, 0, cv::INTER_LINEAR);
    } else {
      out = img;
    }

    fpsCount++;
    auto now = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(now - t0).count();
    if (sec >= 1.0) {
      curFps = fpsCount / sec;
      std::printf("\rKMS TRY FPS: %.2f", curFps);
      std::fflush(stdout);
      fpsCount = 0;
      t0 = now;
    }

    if (drawFps) {
      cv::putText(out,
                  cv::format("FPS %.1f", curFps),
                  cv::Point(20, 40),
                  cv::FONT_HERSHEY_SIMPLEX,
                  1.0,
                  cv::Scalar(0, 255, 0),
                  2,
                  cv::LINE_AA);
    }

    writer.write(out);
  }

  std::puts("\nExit kms try.");
  writer.release();
  close(fd);
  return 0;
}

