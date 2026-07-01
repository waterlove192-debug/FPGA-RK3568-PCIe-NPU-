#!/usr/bin/env python3
"""
Unified RKNN Benchmark Script
Tests pure NPU inference time for any RKNN model
Usage: python benchmark_rknn.py <model.rknn> [iterations]
"""

import numpy as np
import time
import sys
import os

try:
    from rknnlite.api import RKNNLite
except ImportError:
    print("Error: rknnlite not installed. Run on board with RKNN environment.")
    sys.exit(1)

def benchmark_model(model_path, iterations=50):
    """Benchmark pure NPU inference time for an RKNN model."""
    
    print("=" * 60)
    print(f"RKNN Model Benchmark")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Iterations: {iterations}")
    
    # Load model
    rknn = RKNNLite()
    ret = rknn.load_rknn(model_path)
    if ret != 0:
        print(f"Error: Failed to load model: {model_path}")
        return None
    
    # Init runtime
    ret = rknn.init_runtime()
    if ret != 0:
        print(f"Error: Failed to init runtime")
        return None
    
    # Get input shape
    input_info = rknn.get_sdk_version()
    print(f"SDK Version: {input_info}")
    
    # Create dummy input (1, 640, 640, 3) RGB - need 4D with batch dimension!
    # Most detection models use 640x640
    dummy_input = np.random.randint(0, 255, (1, 640, 640, 3), dtype=np.uint8)
    
    # Warm up
    print("\nWarming up (5 iterations)...")
    for _ in range(5):
        _ = rknn.inference(inputs=[dummy_input])
    
    # Benchmark
    print(f"Running benchmark ({iterations} iterations)...")
    times = []
    for i in range(iterations):
        t0 = time.perf_counter()
        _ = rknn.inference(inputs=[dummy_input])
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms
        
        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{iterations}")
    
    # Statistics
    times = np.array(times)
    avg_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    fps = 1000.0 / avg_time
    
    print("\n" + "=" * 60)
    print("Results:")
    print("=" * 60)
    print(f"  Average: {avg_time:.2f} ms")
    print(f"  Std Dev: {std_time:.2f} ms")
    print(f"  Min:     {min_time:.2f} ms")
    print(f"  Max:     {max_time:.2f} ms")
    print(f"  FPS:     {fps:.1f}")
    print("=" * 60)
    
    rknn.release()
    
    return {
        'model': os.path.basename(model_path),
        'avg_ms': avg_time,
        'fps': fps,
        'std_ms': std_time
    }

def main():
    if len(sys.argv) < 2:
        print("Usage: python benchmark_rknn.py <model.rknn> [iterations]")
        print("\nExample:")
        print("  python benchmark_rknn.py best_stg1_turbo.rknn 50")
        print("  python benchmark_rknn.py YoloV5-NPU-main/rk3568/yolov5n.rknn 50")
        return
    
    model_path = sys.argv[1]
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found: {model_path}")
        return
    
    benchmark_model(model_path, iterations)

if __name__ == "__main__":
    main()
