#!/usr/bin/env python3
"""
Regression tests and benchmarks for deflicker.py.

Usage:
    python3 test_deflicker.py generate    # Save reference correction arrays
    python3 test_deflicker.py verify      # Compare against reference data
    python3 test_deflicker.py benchmark   # Time cv2 vs scipy upscale + fps
    python3 test_deflicker.py all         # Run verify + benchmark
"""

import sys
import os
import time
import subprocess
import numpy as np

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DATA = os.path.join(SCRIPT_DIR, 'tmp', 'test_data')
C1608 = "/mnt/d/Videos/Port Macquarie Latin Festival 2026/C1608.MP4"
C1595 = "/mnt/d/Videos/Port Macquarie Latin Festival 2026/C1595.MP4"


def _check_test_data():
    required = ['c1608_row_avgs.npy', 'c1608_temporal_median_2d.npy',
                 'c1608_running_mean_1d.npy', 'c1595_pixel_max.npy',
                 'c1595_pixel_std.npy', 'c1595_crop_shape.npy']
    for f in required:
        if not os.path.exists(os.path.join(TEST_DATA, f)):
            print(f"Missing test data: {f}")
            print("Run: python3 test_deflicker.py generate")
            return False
    return True


# ─────────────────────── generate ───────────────────────

def cmd_generate():
    """Generate reference test data from current code."""
    from deflicker import (get_video_info, measure_row_brightness, read_all_frames,
                           approach_temporal_median, approach_running_mean)

    os.makedirs(TEST_DATA, exist_ok=True)

    # C1608: temporal-median + running-mean references
    print("=== Generating C1608 reference data ===")
    info = get_video_info(C1608)
    row_avgs, meas_h, meas_w = measure_row_brightness(C1608, info, max_duration=5, start_time=30)
    pixel_data, _, _ = read_all_frames(C1608, info, max_duration=5, start_time=30)

    corrections_2d = approach_temporal_median(pixel_data, row_avgs,
                                              {'radius': 2, 'dark_floor': 25, 'fps': info['fps']})
    corrections_1d = approach_running_mean(row_avgs,
                                            {'window': 300, 'clamp': 1.30, 'dark_floor': 25,
                                             'spatial_sigma': 6, 'fps': info['fps']})

    np.save(os.path.join(TEST_DATA, 'c1608_row_avgs.npy'), row_avgs)
    np.save(os.path.join(TEST_DATA, 'c1608_temporal_median_2d.npy'), corrections_2d)
    np.save(os.path.join(TEST_DATA, 'c1608_running_mean_1d.npy'), corrections_1d)
    print(f"  Saved C1608 data: row_avgs {row_avgs.shape}, 2d {corrections_2d.shape}, 1d {corrections_1d.shape}")

    # C1595: spot detection reference
    print("\n=== Generating C1595 reference data ===")
    info = get_video_info(C1595)
    h, w = info['height'], info['width']
    scan_h = min(h // 3, 720)

    cmd = ['ffmpeg', '-hwaccel', 'cuda', '-ss', '128', '-t', '5', '-i', C1595,
           '-vf', f'crop={w}:{scan_h}:0:0,format=gray',
           '-f', 'rawvideo', '-pix_fmt', 'gray', '-v', 'error', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    crop_frames = []
    crop_size = w * scan_h
    while True:
        raw = proc.stdout.read(crop_size)
        if len(raw) < crop_size:
            break
        crop_frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(scan_h, w))
    proc.wait()
    crop_data = np.stack(crop_frames).astype(np.float32)

    np.save(os.path.join(TEST_DATA, 'c1595_pixel_max.npy'), crop_data.max(axis=0))
    np.save(os.path.join(TEST_DATA, 'c1595_pixel_std.npy'), crop_data.std(axis=0))
    np.save(os.path.join(TEST_DATA, 'c1595_crop_shape.npy'),
            np.array([crop_data.shape[0], scan_h, w]))
    print(f"  Saved C1595 detection arrays")
    print("\nDone!")


# ─────────────────────── verify ───────────────────────

def cmd_verify():
    """Verify current code against reference data."""
    if not _check_test_data():
        return False

    from deflicker import (get_video_info, measure_row_brightness, read_all_frames,
                           approach_temporal_median, approach_running_mean)

    all_pass = True

    # Test 1: temporal-median corrections match reference
    print("=== Test 1: temporal-median corrections ===")
    info = get_video_info(C1608)
    row_avgs, _, _ = measure_row_brightness(C1608, info, max_duration=5, start_time=30)
    pixel_data, _, _ = read_all_frames(C1608, info, max_duration=5, start_time=30)

    corrections_2d = approach_temporal_median(pixel_data, row_avgs,
                                              {'radius': 2, 'dark_floor': 25, 'fps': info['fps']})
    ref = np.load(os.path.join(TEST_DATA, 'c1608_temporal_median_2d.npy'))
    diff = np.abs(corrections_2d - ref)
    passed = diff.max() < 1e-4
    print(f"  max diff = {diff.max():.8f}, mean diff = {diff.mean():.10f}")
    print(f"  {'PASS' if passed else 'FAIL'}")
    all_pass &= passed

    # Test 2: running-mean corrections match reference
    print("\n=== Test 2: running-mean corrections ===")
    corrections_1d = approach_running_mean(row_avgs,
                                            {'window': 300, 'clamp': 1.30, 'dark_floor': 25,
                                             'spatial_sigma': 6, 'fps': info['fps']})
    ref_1d = np.load(os.path.join(TEST_DATA, 'c1608_running_mean_1d.npy'))
    diff_1d = np.abs(corrections_1d - ref_1d)
    passed = diff_1d.max() < 1e-4
    print(f"  max diff = {diff_1d.max():.8f}, mean diff = {diff_1d.mean():.10f}")
    print(f"  {'PASS' if passed else 'FAIL'}")
    all_pass &= passed

    # Test 3: spot-replace detects both C1595 bulbs with fixed thresholds
    print("\n=== Test 3: spot-replace detection (fixed thresholds) ===")
    pixel_max = np.load(os.path.join(TEST_DATA, 'c1595_pixel_max.npy'))
    pixel_std = np.load(os.path.join(TEST_DATA, 'c1595_pixel_std.npy'))

    # New fixed thresholds: bright_threshold=150, std_threshold=40
    bright_thresh = 150
    std_thresh = 40
    spots = (pixel_max > bright_thresh) & (pixel_std > std_thresh)
    n_spots = spots.sum()

    # Check bulb locations (4K coordinates in the crop)
    bulb1_ok = False
    bulb2_ok = False
    for name, y, x in [("Bulb1", 24, 1406), ("Bulb2", 8, 1760)]:
        region = spots[max(0,y-10):y+11, max(0,x-10):x+11]
        detected = region.sum() > 0
        print(f"  {name} at ({y},{x}): {'DETECTED' if detected else 'MISSED'} ({region.sum()} pixels in 21x21 region)")
        if name == "Bulb1":
            bulb1_ok = detected
        else:
            bulb2_ok = detected

    passed = bulb1_ok and bulb2_ok
    print(f"  Total spots: {n_spots}")
    print(f"  {'PASS' if passed else 'FAIL'} — both bulbs {'detected' if passed else 'NOT detected'}")
    all_pass &= passed

    # Test 4: cv2 upscale available and produces reasonable output
    print("\n=== Test 4: cv2 upscale check ===")
    try:
        import cv2
        corr = np.ones((540, 960), dtype=np.float32) * 1.02
        result = cv2.resize(corr, (3840, 2160), interpolation=cv2.INTER_LINEAR)
        passed = abs(result.mean() - 1.02) < 0.001 and result.shape == (2160, 3840)
        print(f"  cv2.resize available: shape {result.shape}, mean={result.mean():.4f}")
        print(f"  {'PASS' if passed else 'FAIL'}")
    except ImportError:
        print(f"  cv2 not available, using scipy fallback")
        print(f"  SKIP")

    print(f"\n{'='*40}")
    print(f"  Overall: {'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")
    print(f"{'='*40}")
    return all_pass


# ─────────────────────── benchmark ───────────────────────

def cmd_benchmark():
    """Benchmark performance of key operations."""
    all_pass = True

    # Benchmark 1: cv2 vs scipy upscale
    print("=== Benchmark 1: 2D correction upscale (540p → 4K) ===")
    corr = np.random.uniform(0.95, 1.05, (540, 960)).astype(np.float32)

    try:
        import cv2
        t0 = time.time()
        for _ in range(100):
            cv2.resize(corr, (3840, 2160), interpolation=cv2.INTER_LINEAR)
        cv2_ms = (time.time() - t0) / 100 * 1000
        cv2_fps = 1000 / cv2_ms
        print(f"  cv2.resize:     {cv2_ms:.1f}ms per frame ({cv2_fps:.0f} fps equivalent)")
        # Performance gate: cv2 should be > 100fps for upscale
        passed = cv2_fps > 100
        print(f"  {'PASS' if passed else 'FAIL'} — cv2 upscale {'>' if passed else '<'} 100 fps")
        all_pass &= passed
    except ImportError:
        cv2_ms = None
        print(f"  cv2: not available (SKIP)")

    from scipy.ndimage import zoom
    t0 = time.time()
    for _ in range(3):
        zoom(corr, (4, 4), order=1)
    scipy_ms = (time.time() - t0) / 3 * 1000
    print(f"  scipy.ndimage.zoom: {scipy_ms:.1f}ms per frame ({1000/scipy_ms:.0f} fps equivalent)")

    if cv2_ms:
        speedup = scipy_ms / cv2_ms
        print(f"  Speedup: {speedup:.0f}x")
        passed = speedup > 20
        print(f"  {'PASS' if passed else 'FAIL'} — speedup {'>' if passed else '<'} 20x")
        all_pass &= passed

    # Benchmark 2: _fast_median vs np.median
    print("\n=== Benchmark 2: _fast_median vs np.median (540p, r=2) ===")
    from deflicker import _fast_median
    pixel_data = np.random.uniform(50, 200, (301, 540, 960)).astype(np.float32)

    t0 = time.time()
    for t in range(50):
        t0_idx = max(0, t - 2)
        t1_idx = min(301, t + 3)
        np.median(pixel_data[t0_idx:t1_idx], axis=0)
    np_ms = (time.time() - t0) / 50 * 1000

    t0 = time.time()
    for t in range(50):
        t0_idx = max(0, t - 2)
        t1_idx = min(301, t + 3)
        _fast_median(pixel_data[t0_idx:t1_idx], axis=0)
    fast_ms = (time.time() - t0) / 50 * 1000

    speedup = np_ms / fast_ms
    print(f"  np.median:    {np_ms:.1f}ms per frame ({1000/np_ms:.0f} fps)")
    print(f"  _fast_median: {fast_ms:.1f}ms per frame ({1000/fast_ms:.0f} fps)")
    print(f"  Speedup: {speedup:.1f}x")
    passed = speedup > 1.3
    print(f"  {'PASS' if passed else 'FAIL'} — _fast_median {'>' if passed else '<'} 1.3x faster")
    all_pass &= passed

    # Verify correctness
    window = pixel_data[:5]
    np_result = np.median(window, axis=0)
    fast_result = _fast_median(window, axis=0)
    diff = np.abs(np_result - fast_result).max()
    passed = diff < 1e-5
    print(f"  Correctness: max diff = {diff:.8f} — {'PASS' if passed else 'FAIL'}")
    all_pass &= passed

    # Benchmark 3: full temporal-median compute pipeline
    print("\n=== Benchmark 3: Full temporal-median compute (301 frames, 540p) ===")
    if _check_test_data():
        from deflicker import approach_temporal_median, read_all_frames, get_video_info
        row_avgs = np.load(os.path.join(TEST_DATA, 'c1608_row_avgs.npy'))
        info = get_video_info(C1608)
        pixel_data, _, _ = read_all_frames(C1608, info, max_duration=5, start_time=30)

        t0 = time.time()
        approach_temporal_median(pixel_data, row_avgs,
                                {'radius': 2, 'dark_floor': 25, 'fps': info['fps']})
        compute_s = time.time() - t0
        n_frames = pixel_data.shape[0]
        compute_fps = n_frames / compute_s
        print(f"  Compute: {compute_s:.1f}s for {n_frames} frames ({compute_fps:.1f} fps)")
        # Performance gate: compute should be > 30fps
        passed = compute_fps > 30
        print(f"  {'PASS' if passed else 'FAIL'} — compute {'>' if passed else '<'} 30 fps")
        all_pass &= passed
    else:
        print(f"  Skipped — no test data")

    print(f"\n{'='*40}")
    print(f"  Benchmarks: {'ALL PASSED' if all_pass else 'SOME FAILED'}")
    print(f"{'='*40}")
    return all_pass


# ─────────────────────── main ───────────────────────

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == 'generate':
        cmd_generate()
    elif cmd == 'verify':
        success = cmd_verify()
        sys.exit(0 if success else 1)
    elif cmd == 'benchmark':
        cmd_benchmark()
    elif cmd == 'all':
        success = cmd_verify()
        print()
        cmd_benchmark()
        sys.exit(0 if success else 1)
    else:
        print(f"Unknown command: {cmd}")
        print("Use: generate, verify, benchmark, all")
        sys.exit(1)


if __name__ == '__main__':
    main()
