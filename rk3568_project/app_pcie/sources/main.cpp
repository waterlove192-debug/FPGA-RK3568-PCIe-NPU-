#include "../includes/pcie_dma_read_test.h"
#include <iostream>
#include <chrono>
#include <cstdint>
#include <cstddef>
#include <opencv2/opencv.hpp>
using namespace std;

#define IMAGE_WIDTH  640
#define IMAGE_HEIGHT 640
#define BYTES_PER_PIXEL 2
#define LINE_BYTES (IMAGE_WIDTH * BYTES_PER_PIXEL)
#define LINE_DWORDS (LINE_BYTES / 4)
#define DISPLAY_CROP_LEFT_COLS_DEFAULT 0


int open_pci_driver(void);
void cmd_operation(int fd, unsigned char cmd, COMMAND_OPERATION *cmd_op);
int nano_delay(long delay);
void rgb565_to_rgb888(const uint16_t* image565, uint8_t* image888, size_t num_pixels);


int pci_driver_fd;
COMMAND_OPERATION command_operation;

DMA_OPERATION dma_operation;
uint8_t* image_buf_temp = (uint8_t*)malloc(IMAGE_WIDTH * IMAGE_HEIGHT * 2);
uint8_t* image_buf_888 = (uint8_t*)malloc(IMAGE_WIDTH * IMAGE_HEIGHT * 3);
int open_pci_driver(void)
{
	int fd;
	
	fd = open(PCIE_DRIVER_FILE_PATH, O_RDWR);
	
	if(fd < 0)
	{
		perror("open fail\n");
		return -1;
	}
	return fd;
}

void cmd_operation(int fd, unsigned char cmd, COMMAND_OPERATION *cmd_op)
{
	unsigned int w_data = 0;
	unsigned int r_data = 0;
	unsigned int i = 0;
	unsigned int j = 0;
	unsigned int cnt = 0;
	unsigned long temp_bar_len;
	int value = 0;
	char pci_info[20][20];
	char unit[5][10] = {"B", "KB", "MB", "GB", "TB"};
	void *vaddr1, *vaddr2;
	switch(cmd)
	{
		case info_num:
			cmd_op->delay = 0;
			read(fd, cmd_op, sizeof(COMMAND_OPERATION));								/* 璇诲彇pcie淇℃伅 */
			sprintf(pci_info[cnt++], "%04x", cmd_op->get_pci_dev_info.vendor_id);
			sprintf(pci_info[cnt++], "%04x", cmd_op->get_pci_dev_info.device_id);
			if(cmd_op->cap_info.cap_status == 1)
			{
				strcpy(pci_info[cnt++],  "Up");
				printf("PCIe link successful\n");
				printf("PCIe link successful\n");
			}
			else
			{
				strcpy(pci_info[cnt++],  "Down");
				printf("PCIe link failure !!!\n");
				printf("PCIe link failure !!!\n");
			}
			sprintf(pci_info[cnt++], "Gen%x", cmd_op->get_pci_dev_info.link_speed);
			sprintf(pci_info[cnt++], "x%x", cmd_op->get_pci_dev_info.link_width);
			strcpy(pci_info[cnt++],  "No");
			for(i = 0; i <= 5; i++)
			{
				sprintf(pci_info[cnt++], "%08lx", cmd_op->get_pci_dev_info.bar[i].bar_base);
			}
			for(i = 0; i <= 5; i++)
			{
				value = 0;
				temp_bar_len = cmd_op->get_pci_dev_info.bar[i].bar_len;
				while(temp_bar_len >= 1024)
				{
					temp_bar_len = temp_bar_len / 1024;
					value++;
				}
				printf(pci_info[cnt++], "%d%s", temp_bar_len, unit[value]);
			}
			printf(pci_info[cnt++], "%d", cmd_op->get_pci_dev_info.mps);
			printf(pci_info[cnt++], "%d", cmd_op->get_pci_dev_info.mrrs);
			
		break;

		
		case performance_num:
		
		break;
		default:
		break;
	}

}

int nano_delay(long delay)
{
    if (delay <= 0) {
        return 0;
    }

    auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(delay);
    while (std::chrono::steady_clock::now() < deadline) {
    }

    return 0;
}

void rgb565_to_rgb888(const uint16_t* image565, uint8_t* image888, size_t num_pixels) {
    for (size_t i = 0; i < num_pixels; ++i) {
        uint16_t pixel = image565[i];
        uint8_t r = ((pixel >> 11) & 0x1F) << 3;
        uint8_t g = ((pixel >> 5 ) & 0x3F) << 2;
        uint8_t b = (pixel & 0x1F) << 3;

        image888[3*i]     = r;
        image888[3*i + 1] = g;
        image888[3*i + 2] = b;
    }
}

int main(int argc, char** argv) {
    int display_crop_left_cols = DISPLAY_CROP_LEFT_COLS_DEFAULT;
    int line_gap_us = 0;
    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "-shift") == 0 || strcmp(argv[i], "--shift") == 0) && (i + 1 < argc)) {
            display_crop_left_cols = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "--line-gap-us") == 0 || strcmp(argv[i], "--line-gap") == 0 || strcmp(argv[i], "-gap") == 0) && (i + 1 < argc)) {
            line_gap_us = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [-shift N] [--line-gap-us N]\n", argv[0]);
            printf("  -shift N : crop N columns from the left in display window (default %d)\n",
                   DISPLAY_CROP_LEFT_COLS_DEFAULT);
            printf("  --line-gap-us N : wait N microseconds between per-line DMA write/read (default 0)\n");
            return 0;
        }
    }
    if (display_crop_left_cols < 0) display_crop_left_cols = 0;
    if (display_crop_left_cols >= IMAGE_WIDTH) display_crop_left_cols = IMAGE_WIDTH - 1;
    if (line_gap_us < 0) line_gap_us = 0;
    printf("Display crop left cols = %d\n", display_crop_left_cols);
    printf("Line gap us = %d\n", line_gap_us);

    pci_driver_fd = open_pci_driver();
    uint16_t* image_buf = reinterpret_cast<uint16_t*>(image_buf_temp);
    if (pci_driver_fd >= 0) {
        cmd_operation(pci_driver_fd, info_num, &command_operation);
        printf("The tandem load base address is [ Bar0 ]\n");
    } else {
        printf("PCIe Device Open Fail !!!\n");
        return -1;
    }

    // Map once and reuse DMA buffer for all frames.
    dma_operation.current_len = LINE_DWORDS;
    dma_operation.offset_addr = 0;
    memset(dma_operation.data.write_buf, 0, DMA_MAX_PACKET_SIZE);
    memset(dma_operation.data.read_buf, 0, DMA_MAX_PACKET_SIZE);
    if (ioctl(pci_driver_fd, PCI_MAP_ADDR_CMD, &dma_operation) < 0) {
        perror("PCI_MAP_ADDR_CMD failed");
        close(pci_driver_fd);
        return -1;
    }

    char input[10];
    const char* auto_start_env = std::getenv("AUTO_START_CAPTURE");
    bool auto_start_capture = (auto_start_env != nullptr && std::strcmp(auto_start_env, "0") != 0);
    bool continuous_capture = auto_start_capture;
    cv::namedWindow("Converted Image", cv::WINDOW_NORMAL);
    cv::resizeWindow("Converted Image", 640, 640);

    int frame_count = 0;
    int warmup_frames_remaining = auto_start_capture ? 1 : 0;
    double total_time = 0.0;
    double overlay_avg_fps = 0.0;
    double overlay_inst_fps = 0.0;
    auto start_time = std::chrono::high_resolution_clock::now();
    auto last_print_time = start_time;

    while (1) {
        if (!continuous_capture) {
            printf("Press y to start capture, q to quit: ");
            if (fgets(input, sizeof(input), stdin) == NULL) continue;
            input[strcspn(input, "\n")] = '\0';

            if (strcmp(input, "y") == 0) {
                continuous_capture = true;
                warmup_frames_remaining = 1;
                frame_count = 0;
                total_time = 0.0;
                start_time = std::chrono::high_resolution_clock::now();
                last_print_time = start_time;
            } else if (strcmp(input, "q") == 0) {
                break;
            }
            continue;
        }

        auto frame_start = std::chrono::high_resolution_clock::now();

        // Capture one frame line-by-line to keep line/frame alignment stable.
        for (int i = 0; i < IMAGE_HEIGHT; i++) {
            ioctl(pci_driver_fd, PCI_DMA_WRITE_CMD, &dma_operation);
            if (line_gap_us > 0) {
                nano_delay(static_cast<long>(line_gap_us) * 1000L);
            }
            ioctl(pci_driver_fd, PCI_READ_FROM_KERNEL_CMD, &dma_operation);
            memcpy(image_buf_temp + i * LINE_BYTES, dma_operation.data.read_buf, LINE_BYTES);
        }

        auto frame_end = std::chrono::high_resolution_clock::now();
        double frame_time = std::chrono::duration<double>(frame_end - frame_start).count();

        if (warmup_frames_remaining > 0) {
            warmup_frames_remaining--;
            frame_count = 0;
            total_time = 0.0;
            start_time = frame_end;
            last_print_time = frame_end;
            continue;
        }

        total_time += frame_time;
        frame_count++;

        rgb565_to_rgb888(image_buf, image_buf_888, IMAGE_WIDTH * IMAGE_HEIGHT);

        cv::Mat img(IMAGE_HEIGHT, IMAGE_WIDTH, CV_8UC3, image_buf_888);
        cv::cvtColor(img, img, cv::COLOR_RGB2BGR);
        int crop_left = display_crop_left_cols;
        if (crop_left < 0) crop_left = 0;
        if (crop_left >= IMAGE_WIDTH) crop_left = IMAGE_WIDTH - 1;
        cv::Rect roi(crop_left, 0, IMAGE_WIDTH - crop_left, IMAGE_HEIGHT);
        cv::Mat view = img(roi);

        auto current_time = std::chrono::high_resolution_clock::now();
        overlay_inst_fps = (frame_time > 0.0) ? (1.0 / frame_time) : 0.0;
        if (std::chrono::duration<double>(current_time - last_print_time).count() >= 1.0) {
            double avg_fps = frame_count / total_time;
            double instant_fps = 1.0 / frame_time;
            overlay_avg_fps = avg_fps;
            overlay_inst_fps = instant_fps;

            printf("\rAvg FPS: %.2f | Inst FPS: %.2f | Frames: %d", avg_fps, instant_fps, frame_count);
            fflush(stdout);

            frame_count = 0;
            total_time = 0.0;
            last_print_time = current_time;
        }

        cv::rectangle(view, cv::Rect(10, 10, 260, 56), cv::Scalar(30, 30, 30), cv::FILLED);
        cv::putText(view,
                    cv::format("DMA FPS %.1f", overlay_inst_fps),
                    cv::Point(18, 32),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.65,
                    cv::Scalar(0, 255, 255),
                    2,
                    cv::LINE_AA);
        cv::putText(view,
                    cv::format("AVG FPS %.1f", overlay_avg_fps),
                    cv::Point(18, 56),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.58,
                    cv::Scalar(255, 255, 255),
                    1,
                    cv::LINE_AA);
        cv::imshow("Converted Image", view);

        int key = cv::waitKey(1);
        if (key == 'q' || key == 'Q') {
            break;
        } else if (key == 's' || key == 'S') {
            continuous_capture = false;
            printf("\nCapture paused\n");
        }
    }

    ioctl(pci_driver_fd, PCI_UMAP_ADDR_CMD, &dma_operation);
    cv::destroyAllWindows();
    close(pci_driver_fd);
    printf("\nExit main\n");
    return 0;
}





