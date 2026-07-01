#include "../includes/pcie_dma_read_test.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kImageWidth = 640;
constexpr int kImageHeight = 640;
constexpr int kBytesPerPixel = 2;
constexpr int kLineBytes = kImageWidth * kBytesPerPixel;
constexpr int kLineDwords = kLineBytes / 4;

int open_pci_driver() {
  int fd = open(PCIE_DRIVER_FILE_PATH, O_RDWR);
  if (fd < 0) {
    perror("open pci driver");
  }
  return fd;
}

void rgb565_to_rgb888(const uint16_t* src, uint8_t* dst, size_t pixels) {
  for (size_t i = 0; i < pixels; ++i) {
    const uint16_t pixel = src[i];
    dst[3 * i + 0] = static_cast<uint8_t>(((pixel >> 11) & 0x1F) << 3);
    dst[3 * i + 1] = static_cast<uint8_t>(((pixel >> 5) & 0x3F) << 2);
    dst[3 * i + 2] = static_cast<uint8_t>((pixel & 0x1F) << 3);
  }
}

int busy_delay_us(int delay_us) {
  if (delay_us <= 0) {
    return 0;
  }
  const auto start = clock_gettime;
  (void)start;
  struct timespec t0 {};
  struct timespec t1 {};
  clock_gettime(CLOCK_MONOTONIC, &t0);
  while (true) {
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const long long dt_ns =
        static_cast<long long>(t1.tv_sec - t0.tv_sec) * 1000000000LL +
        static_cast<long long>(t1.tv_nsec - t0.tv_nsec);
    if (dt_ns >= static_cast<long long>(delay_us) * 1000LL) {
      break;
    }
  }
  return 0;
}

bool capture_frame(int fd, DMA_OPERATION& dma, std::vector<uint8_t>& frame565,
                   int line_gap_us) {
  for (int y = 0; y < kImageHeight; ++y) {
    if (ioctl(fd, PCI_DMA_WRITE_CMD, &dma) < 0) {
      perror("PCI_DMA_WRITE_CMD");
      return false;
    }
    if (line_gap_us > 0) {
      busy_delay_us(line_gap_us);
    }
    if (ioctl(fd, PCI_READ_FROM_KERNEL_CMD, &dma) < 0) {
      perror("PCI_READ_FROM_KERNEL_CMD");
      return false;
    }
    std::memcpy(frame565.data() + y * kLineBytes, dma.data.read_buf, kLineBytes);
  }
  return true;
}

bool save_bmp(const std::string& path, const std::vector<uint8_t>& rgb) {
  const int row_stride = ((kImageWidth * 3 + 3) / 4) * 4;
  const int pixel_bytes = row_stride * kImageHeight;
  const int file_size = 54 + pixel_bytes;

  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) {
    std::perror(("open output " + path).c_str());
    return false;
  }

  unsigned char file_header[14] = {
      'B', 'M',
      static_cast<unsigned char>(file_size),
      static_cast<unsigned char>(file_size >> 8),
      static_cast<unsigned char>(file_size >> 16),
      static_cast<unsigned char>(file_size >> 24),
      0, 0, 0, 0,
      54, 0, 0, 0};

  unsigned char info_header[40] = {
      40, 0, 0, 0,
      static_cast<unsigned char>(kImageWidth),
      static_cast<unsigned char>(kImageWidth >> 8),
      static_cast<unsigned char>(kImageWidth >> 16),
      static_cast<unsigned char>(kImageWidth >> 24),
      static_cast<unsigned char>(kImageHeight),
      static_cast<unsigned char>(kImageHeight >> 8),
      static_cast<unsigned char>(kImageHeight >> 16),
      static_cast<unsigned char>(kImageHeight >> 24),
      1, 0,
      24, 0,
      0, 0, 0, 0,
      static_cast<unsigned char>(pixel_bytes),
      static_cast<unsigned char>(pixel_bytes >> 8),
      static_cast<unsigned char>(pixel_bytes >> 16),
      static_cast<unsigned char>(pixel_bytes >> 24),
      0x13, 0x0B, 0, 0,
      0x13, 0x0B, 0, 0,
      0, 0, 0, 0,
      0, 0, 0, 0};

  ofs.write(reinterpret_cast<const char*>(file_header), sizeof(file_header));
  ofs.write(reinterpret_cast<const char*>(info_header), sizeof(info_header));

  std::vector<uint8_t> row(static_cast<size_t>(row_stride), 0);
  for (int y = kImageHeight - 1; y >= 0; --y) {
    for (int x = 0; x < kImageWidth; ++x) {
      const size_t src = static_cast<size_t>(y) * kImageWidth * 3 + x * 3;
      const size_t dst = static_cast<size_t>(x) * 3;
      row[dst + 0] = rgb[src + 2];
      row[dst + 1] = rgb[src + 1];
      row[dst + 2] = rgb[src + 0];
    }
    ofs.write(reinterpret_cast<const char*>(row.data()), row_stride);
  }
  return ofs.good();
}

}  // namespace

int main(int argc, char** argv) {
  std::string output = "/tmp/pcie_frame.bmp";
  int line_gap_us = 0;
  int warmup_frames = 1;

  for (int i = 1; i < argc; ++i) {
    if ((std::strcmp(argv[i], "-o") == 0 || std::strcmp(argv[i], "--output") == 0) &&
        (i + 1 < argc)) {
      output = argv[++i];
    } else if ((std::strcmp(argv[i], "-gap") == 0 ||
                std::strcmp(argv[i], "--gap") == 0 ||
                std::strcmp(argv[i], "--line-gap-us") == 0) &&
               (i + 1 < argc)) {
      line_gap_us = std::atoi(argv[++i]);
    } else if ((std::strcmp(argv[i], "-warmup") == 0 ||
                std::strcmp(argv[i], "--warmup") == 0) &&
               (i + 1 < argc)) {
      warmup_frames = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
      std::printf("Usage: %s [-o file.bmp] [-gap us] [-warmup n]\n", argv[0]);
      return 0;
    }
  }

  if (line_gap_us < 0) line_gap_us = 0;
  if (warmup_frames < 0) warmup_frames = 0;

  int fd = open_pci_driver();
  if (fd < 0) {
    return 1;
  }

  DMA_OPERATION dma {};
  dma.current_len = kLineDwords;
  dma.offset_addr = 0;
  std::memset(dma.data.write_buf, 0, DMA_MAX_PACKET_SIZE);
  std::memset(dma.data.read_buf, 0, DMA_MAX_PACKET_SIZE);
  if (ioctl(fd, PCI_MAP_ADDR_CMD, &dma) < 0) {
    perror("PCI_MAP_ADDR_CMD");
    close(fd);
    return 1;
  }

  std::vector<uint8_t> frame565(static_cast<size_t>(kImageWidth) * kImageHeight * 2);
  std::vector<uint8_t> frame888(static_cast<size_t>(kImageWidth) * kImageHeight * 3);

  for (int i = 0; i < warmup_frames; ++i) {
    if (!capture_frame(fd, dma, frame565, line_gap_us)) {
      ioctl(fd, PCI_UMAP_ADDR_CMD, &dma);
      close(fd);
      return 1;
    }
  }

  if (!capture_frame(fd, dma, frame565, line_gap_us)) {
    ioctl(fd, PCI_UMAP_ADDR_CMD, &dma);
    close(fd);
    return 1;
  }

  rgb565_to_rgb888(reinterpret_cast<const uint16_t*>(frame565.data()), frame888.data(),
                   static_cast<size_t>(kImageWidth) * kImageHeight);

  if (!save_bmp(output, frame888)) {
    ioctl(fd, PCI_UMAP_ADDR_CMD, &dma);
    close(fd);
    return 1;
  }

  ioctl(fd, PCI_UMAP_ADDR_CMD, &dma);
  close(fd);

  std::printf("saved %s\n", output.c_str());
  return 0;
}
