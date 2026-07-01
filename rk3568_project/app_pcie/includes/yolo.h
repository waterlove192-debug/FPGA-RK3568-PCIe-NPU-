#pragma once

#include <opencv2/core/mat.hpp>

// Initialize YOLO/RKNN once before inference.
void yolo_init();

// Run YOLO on a BGR frame and show detection result.
void yolo_run(const cv::Mat &frame);
