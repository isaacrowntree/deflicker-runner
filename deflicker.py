#!/usr/bin/env python3
"""
LED Deflicker — Multiple approaches for removing LED PWM flicker from video.

All approaches share the same pipeline:
  1. Measure per-row brightness at 540p for every frame
  2. Compute per-row correction factors using the chosen method
  3. Apply corrections at full resolution with CUDA-accelerated decode/encode
  4. Verify results on ceiling and wall regions

Approaches:
  auto            — Auto-detect video type and select best approach
  temporal-median — Temporal median filter (best for whole-frame LED flicker)
  running-mean    — Running temporal baseline (window-frame average per row)
  fft-notch       — FFT notch filter at the LED beat frequency
  bcc             — Color-distance weighted temporal averaging (per-row)
  physical-model  — Fitted LED waveform + rolling shutter model
  hybrid          — FFT notch for LED beat + running mean for broader drift
  global-row      — Global per-frame brightness normalization + per-row residual
  pixel-smooth    — Per-pixel color-distance weighted temporal smooth (true BCC)
  spot-replace    — Full-res targeted bulb/filament deflicker

Usage:
    python3 deflicker.py <approach> <input> <output> [options]
    python3 deflicker.py all <input> <output_dir> [options]   # run all approaches

Common options:
    --qp=N              Output quality (default: 10)
    --start=N           Start time in seconds (default: 0)
    --duration=N        Process N seconds from start (default: full)
    --dark-floor=N      Suppress corrections for dark rows (default: 25)
    --spatial-sigma=N   Row smoothing sigma at 540p (default: 6)

Approach-specific options:
    --window=N          running-mean/hybrid: temporal window (default: 300)
    --clamp=F           running-mean/hybrid/global-row: max correction (default: 1.30)
    --radius=N          temporal-median/bcc/pixel-smooth/spot-replace: temporal radius
    --sigma=F           bcc: color-distance sigma (default: 3.0)
    --pixel-sigma=F     pixel-smooth: per-pixel color sigma (default: 5.0)
    --notch-width=F     fft-notch/hybrid: notch half-width Hz (default: 1.0)
    --readout=F         physical-model: sensor readout time ms (default: 15.0)
    --led-freq=F        fft-notch/physical-model: LED freq Hz (default: 100)
    --bright-threshold=N  spot-replace: min pixel brightness (default: 150)
    --std-threshold=N     spot-replace: min temporal std (default: 40)
    --spots=Y1,X1,Y2,X2  spot-replace: manually specify spot coordinates (4K pixels)
    --spot-sigma=N        spot-replace: correction gaussian sigma in pixels (default: 8)
"""

import subprocess
import sys
import os
import json
import time
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, uniform_filter1d
from scipy.optimize import minimize

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    from scipy.ndimage import zoom as _scipy_zoom
    _HAS_CV2 = False


def _fast_median(arr, axis=0):
    """Median using np.partition — 2x faster than np.median for small windows."""
    n = arr.shape[axis]
    mid = n // 2
    if n % 2 == 1:
        return np.partition(arr, mid, axis=axis)[mid]  # works for axis=0
    else:
        part = np.partition(arr, [mid - 1, mid], axis=axis)
        return (part[mid - 1] + part[mid]) * 0.5


# ─────────────────────────── Config loading ───────────────────────────

def load_presets():
    """Load approach metadata from presets.yml if available."""
    presets_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'presets.yml')
    if not os.path.exists(presets_path):
        return None
    try:
        import yaml
        with open(presets_path) as f:
            return yaml.safe_load(f)
    except ImportError:
        # Minimal YAML parser for our simple structure
        return _parse_presets_simple(presets_path)
    except Exception:
        return None


def _parse_presets_simple(path):
    """Fallback YAML parser — just extracts approach titles and defaults."""
    # We only need the approach titles for display. The actual defaults
    # are hardcoded in parse_opts() for reliability.
    return None


# ─────────────────────────── Shared utilities ───────────────────────────

def get_video_info(path):
    cmd = [
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=r_frame_rate,nb_frames,width,height,duration,pix_fmt',
        '-show_entries', 'format=duration', '-of', 'json', path
    ]
    data = json.loads(subprocess.check_output(cmd, stderr=subprocess.DEVNULL))
    s = data['streams'][0]
    num, den = s['r_frame_rate'].split('/')
    fps = float(num) / float(den)
    duration = float(s.get('duration') or data['format']['duration'])
    nb_frames = int(s.get('nb_frames') or int(duration * fps))
    return {
        'fps': fps, 'duration': duration, 'nb_frames': nb_frames,
        'width': int(s['width']), 'height': int(s['height']),
    }


def measure_row_brightness(path, info, max_duration=None, start_time=None):
    """Measure per-row mean brightness at 540p for every frame."""
    meas_h = 540
    meas_w = int(info['width'] / info['height'] * meas_h)
    meas_w -= meas_w % 2

    start_args = ['-ss', str(start_time)] if start_time else []
    duration_args = ['-t', str(max_duration)] if max_duration else []
    cmd = [
        'ffmpeg', '-hwaccel', 'cuda', *start_args, *duration_args, '-i', path,
        '-vf', f'scale={meas_w}:{meas_h},format=gray',
        '-f', 'rawvideo', '-pix_fmt', 'gray', '-v', 'error', '-'
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    frame_size = meas_w * meas_h
    rows = []
    while True:
        raw = proc.stdout.read(frame_size)
        if len(raw) < frame_size:
            break
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(meas_h, meas_w)
        rows.append(frame.mean(axis=1).astype(np.float32))
    proc.wait()
    print(f"  Measured {len(rows)} frames at {meas_w}x{meas_h}")
    return np.array(rows), meas_h, meas_w


def read_all_frames(path, info, max_duration=None, start_time=None, meas_height=None):
    """Read ALL frames at reduced resolution grayscale into memory for per-pixel processing."""
    if meas_height is None:
        # Auto-select: estimate frame count, target ~4GB max for pixel_data
        fps = info['fps']
        dur = max_duration or info.get('duration', 120)
        est_frames = int(fps * dur)
        # At height h: bytes = est_frames * (w/h_orig * h) * h
        # For 4K (16:9): bytes ≈ est_frames * (16/9 * h) * h ≈ est_frames * 1.78 * h²
        # Target 4GB = 4e9: h² < 4e9 / (1.78 * est_frames)
        max_h = int(np.sqrt(4e9 / (1.78 * est_frames)))
        meas_h = min(540, max(180, max_h))  # clamp to [180, 540]
        meas_h -= meas_h % 2  # ensure even
    else:
        meas_h = meas_height
    meas_w = int(info['width'] / info['height'] * meas_h)
    meas_w -= meas_w % 2

    start_args = ['-ss', str(start_time)] if start_time else []
    duration_args = ['-t', str(max_duration)] if max_duration else []
    cmd = [
        'ffmpeg', '-hwaccel', 'cuda', *start_args, *duration_args, '-i', path,
        '-vf', f'scale={meas_w}:{meas_h},format=gray',
        '-f', 'rawvideo', '-pix_fmt', 'gray', '-v', 'error', '-'
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    frame_size = meas_w * meas_h
    frames = []
    while True:
        raw = proc.stdout.read(frame_size)
        if len(raw) < frame_size:
            break
        frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(meas_h, meas_w))
    proc.wait()
    num_loaded = len(frames)
    all_frames = np.stack(frames)  # uint8, convert to float per-frame in loops
    del frames
    mem_mb = all_frames.nbytes / 1e6
    print(f"  Loaded {num_loaded} frames at {meas_w}x{meas_h} ({mem_mb:.0f}MB, uint8)")
    return all_frames, meas_h, meas_w


def apply_dark_protection(corrections, row_avgs, dark_floor):
    """Fade corrections to 1.0 for dark rows using per-frame brightness."""
    if dark_floor <= 0:
        return corrections
    bright_threshold = dark_floor + 20
    weight = np.clip((row_avgs - dark_floor) / (bright_threshold - dark_floor), 0.0, 1.0)
    return 1.0 + (corrections - 1.0) * weight


def apply_spatial_smoothing(corrections, sigma):
    """Smooth correction curves across rows for each frame."""
    if sigma <= 0:
        return corrections
    for i in range(corrections.shape[0]):
        corrections[i] = gaussian_filter1d(corrections[i], sigma=sigma)
    return corrections


def _upscale_correction(corr_2d, target_h, target_w):
    """Upscale a 2D correction map using cv2 (107x faster) or scipy fallback."""
    if _HAS_CV2:
        c = corr_2d.astype(np.float32) if corr_2d.dtype != np.float32 else corr_2d
        return cv2.resize(c, (target_w, target_h),
                          interpolation=cv2.INTER_LINEAR)
    else:
        zoom_y = target_h / corr_2d.shape[0]
        zoom_x = target_w / corr_2d.shape[1]
        return _scipy_zoom(corr_2d, (zoom_y, zoom_x), order=1)


def apply_corrections_to_video(input_path, output_path, info, corrections, meas_h,
                               qp, max_duration, start_time=None):
    """Apply per-row corrections at full resolution with CUDA decode/NVENC encode."""
    h, w = info['height'], info['width']
    num_frames = corrections.shape[0]
    frame_size = w * h * 3

    # Upscale corrections from meas_h to full height
    meas_rows = np.linspace(0, h, meas_h, endpoint=False) + h / (2 * meas_h)
    full_rows = np.arange(h, dtype=np.float32)
    full_corr = np.zeros((num_frames, h), dtype=np.float32)
    for i in range(num_frames):
        full_corr[i] = np.interp(full_rows, meas_rows, corrections[i])

    start_args = ['-ss', str(start_time)] if start_time else []
    duration_args = ['-t', str(max_duration)] if max_duration else []
    decoder = subprocess.Popen([
        'ffmpeg', '-hwaccel', 'cuda', *start_args, *duration_args, '-i', input_path,
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-v', 'error', '-'
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    encoder = subprocess.Popen([
        'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{w}x{h}', '-r', str(info['fps']), '-i', '-',
        *start_args, *duration_args, '-i', input_path,
        '-map', '0:v', '-map', '1:a',
        '-pix_fmt', 'yuv420p',
        '-c:v', 'h264_nvenc', '-rc', 'constqp', '-qp', str(qp), '-preset', 'p4',
        '-c:a', 'aac', '-b:a', '192k', '-v', 'error', output_path
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    idx = 0
    t0 = time.time()
    while True:
        raw = decoder.stdout.read(frame_size)
        if len(raw) < frame_size:
            break
        if idx < num_frames:
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            result = np.clip(
                frame.astype(np.float32) * full_corr[idx, :, np.newaxis, np.newaxis],
                0, 255).astype(np.uint8)
            encoder.stdin.write(result.tobytes())
        else:
            encoder.stdin.write(raw)
        idx += 1
        if idx % 60 == 0:
            elapsed = time.time() - t0
            print(f"    {idx}/{num_frames} ({idx/elapsed:.1f} fps)", flush=True)

    try: encoder.stdin.close()
    except: pass
    decoder.wait(); encoder.wait()
    print(f"  Encoded {idx} frames in {time.time()-t0:.1f}s")


def apply_2d_corrections_to_video(input_path, output_path, info, corrections_2d,
                                  qp, max_duration, start_time=None):
    """Apply 2D per-pixel corrections at full resolution.

    corrections_2d: (num_frames, meas_h, meas_w) — upscaled bilinearly to full res.
    Uses cv2.resize (107x faster than scipy.ndimage.zoom) when available.
    """
    h, w = info['height'], info['width']
    num_frames = corrections_2d.shape[0]
    frame_size = w * h * 3

    start_args = ['-ss', str(start_time)] if start_time else []
    duration_args = ['-t', str(max_duration)] if max_duration else []
    decoder = subprocess.Popen([
        'ffmpeg', '-hwaccel', 'cuda', *start_args, *duration_args, '-i', input_path,
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-v', 'error', '-'
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    encoder = subprocess.Popen([
        'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{w}x{h}', '-r', str(info['fps']), '-i', '-',
        *start_args, *duration_args, '-i', input_path,
        '-map', '0:v', '-map', '1:a',
        '-pix_fmt', 'yuv420p',
        '-c:v', 'h264_nvenc', '-rc', 'constqp', '-qp', str(qp), '-preset', 'p4',
        '-c:a', 'aac', '-b:a', '192k', '-v', 'error', output_path
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    idx = 0
    t0 = time.time()
    while True:
        raw = decoder.stdout.read(frame_size)
        if len(raw) < frame_size:
            break
        if idx < num_frames:
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            corr_full = _upscale_correction(corrections_2d[idx], h, w)
            result = np.clip(
                frame.astype(np.float32) * corr_full[:, :, np.newaxis],
                0, 255).astype(np.uint8)
            encoder.stdin.write(result.tobytes())
        else:
            encoder.stdin.write(raw)
        idx += 1
        if idx % 30 == 0:
            elapsed = time.time() - t0
            print(f"    {idx}/{num_frames} ({idx/elapsed:.1f} fps)", flush=True)

    try: encoder.stdin.close()
    except: pass
    decoder.wait(); encoder.wait()
    print(f"  Encoded {idx} frames in {time.time()-t0:.1f}s")


def apply_temporal_median_streaming(input_path, output_path, info, opts):
    """Fully streaming temporal-median with rolling window.

    Uses two ffmpeg decoders (measurement-res + full-res) and a deque of
    2*radius+1 measurement frames. Memory: ~200MB instead of ~18GB.
    """
    from collections import deque

    h, w = info['height'], info['width']
    radius = opts.get('radius', 2)
    dark_floor = opts.get('dark_floor', 25)
    qp = opts['qp']
    start_time = opts.get('start')
    max_duration = opts.get('duration')
    est_frames = int(info['fps'] * (max_duration or info.get('duration', 120)))

    # Measurement resolution (fixed 540p — only 5 frames in memory = ~2.6MB)
    meas_h = 540
    meas_w = int(info['width'] / info['height'] * meas_h)
    meas_w -= meas_w % 2
    meas_frame_size = meas_w * meas_h
    fullres_frame_size = w * h * 3

    start_args = ['-ss', str(start_time)] if start_time else []
    duration_args = ['-t', str(max_duration)] if max_duration else []

    # Measurement decoder: software decode (tiny frames, saves NVDEC session)
    meas_decoder = subprocess.Popen([
        'ffmpeg', *start_args, *duration_args, '-i', input_path,
        '-vf', f'scale={meas_w}:{meas_h},format=gray',
        '-f', 'rawvideo', '-pix_fmt', 'gray', '-v', 'error', '-'
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # Full-res decoder: CUDA hardware decode
    fullres_decoder = subprocess.Popen([
        'ffmpeg', '-hwaccel', 'cuda', *start_args, *duration_args, '-i', input_path,
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-v', 'error', '-'
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # Encoder
    encoder = subprocess.Popen([
        'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{w}x{h}', '-r', str(info['fps']), '-i', '-',
        *start_args, *duration_args, '-i', input_path,
        '-map', '0:v', '-map', '1:a',
        '-pix_fmt', 'yuv420p',
        '-c:v', 'h264_nvenc', '-rc', 'constqp', '-qp', str(qp), '-preset', 'p4',
        '-c:a', 'aac', '-b:a', '192k', '-v', 'error', output_path
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Rolling window of measurement frames
    meas_window = deque()
    meas_start_idx = 0   # frame index of first element in deque
    meas_next_read = 0   # next measurement frame index to read
    meas_eof = False

    def _read_meas_frame():
        nonlocal meas_next_read, meas_eof
        if meas_eof:
            return False
        raw = meas_decoder.stdout.read(meas_frame_size)
        if len(raw) < meas_frame_size:
            meas_eof = True
            return False
        meas_window.append(
            np.frombuffer(raw, dtype=np.uint8).reshape(meas_h, meas_w).copy())
        meas_next_read += 1
        return True

    # Pre-fill: read frames 0..radius for the initial window
    for _ in range(radius + 1):
        if not _read_meas_frame():
            break

    print(f"  Streaming at {meas_w}x{meas_h} measurement, "
          f"window={2*radius+1}, ~{est_frames} frames", flush=True)

    # Stats accumulators
    corr_min, corr_max = 1.0, 1.0
    rms_sum, rms_count = 0.0, 0

    t = 0
    t0 = time.time()
    try:
        while True:
            # Read ahead measurement frames to fill window for frame t
            while meas_next_read <= t + radius:
                if not _read_meas_frame():
                    break

            # Read full-res frame
            raw = fullres_decoder.stdout.read(fullres_frame_size)
            if len(raw) < fullres_frame_size:
                break

            if len(meas_window) > 0:
                current_pos = t - meas_start_idx

                # Build window array and compute correction
                window = np.stack(list(meas_window)).astype(np.float32)
                current = window[current_pos]
                target = _fast_median(window, axis=0)

                safe_current = np.maximum(current, 1.0)
                corr = target / safe_current

                if dark_floor > 0:
                    bright_threshold = dark_floor + 20
                    dp_weight = np.clip(
                        (current - dark_floor) / (bright_threshold - dark_floor),
                        0.0, 1.0)
                    corr = 1.0 + (corr - 1.0) * dp_weight

                corr = gaussian_filter(corr, sigma=2.0)
                corr = np.clip(corr, 0.80, 1.20)

                # Stats
                corr_min = min(corr_min, float(corr.min()))
                corr_max = max(corr_max, float(corr.max()))
                dev = corr - 1.0
                rms_sum += float((dev ** 2).sum())
                rms_count += dev.size

                # Upscale and apply to full-res frame
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
                corr_full = _upscale_correction(corr.astype(np.float32), h, w)
                result = np.clip(
                    frame.astype(np.float32) * corr_full[:, :, np.newaxis],
                    0, 255).astype(np.uint8)
                encoder.stdin.write(result.tobytes())
            else:
                encoder.stdin.write(raw)

            t += 1
            if t % 60 == 0:
                elapsed = time.time() - t0
                print(f"    Frame {t}/~{est_frames} ({t/elapsed:.1f} fps)",
                      flush=True)

            # Drop expired frames from the left of the window
            while len(meas_window) > 0 and meas_start_idx < max(0, t - radius):
                meas_window.popleft()
                meas_start_idx += 1

    except BrokenPipeError:
        enc_err = encoder.stderr.read().decode() if encoder.stderr else ''
        print(f"  Encoder died at frame {t}: {enc_err}", flush=True)
        raise

    try: encoder.stdin.close()
    except: pass
    meas_decoder.wait(); fullres_decoder.wait(); encoder.wait()

    rms_pct = np.sqrt(rms_sum / rms_count) * 100 if rms_count > 0 else 0
    print(f"  Corrections: {corr_min:.4f}x to {corr_max:.4f}x, RMS={rms_pct:.2f}%")
    print(f"  Processed {t} frames in {time.time()-t0:.1f}s")


def apply_spot_replace_to_video(input_path, output_path, info, opts):
    """Detect and fix flickering bright spots using tracked centroid correction.

    Pipeline:
      1. Read grayscale frames at full resolution (only top portion)
      2. Detect compact bright cores using morphological erosion
      3. Track each spot's centroid across frames
      4. Compute per-frame brightness delta at tracked position
      5. Apply additive delta with gaussian weight at tracked position
    """
    from scipy.ndimage import binary_erosion, label
    h, w = info['height'], info['width']
    qp = opts['qp']
    start_time = opts.get('start')
    max_duration = opts['duration']
    bright_thresh = opts.get('bright_threshold', 150)
    std_thresh = opts.get('std_threshold', 40)
    spot_sigma = opts.get('spot_sigma', 8)  # gaussian weight sigma for correction

    # Only scan the top portion of frame (where ceiling lights are)
    scan_h = min(h // 3, 720)
    print(f"  Scanning top {scan_h}px at full {w}x resolution for bright spots...")

    start_args = ['-ss', str(start_time)] if start_time else []
    duration_args = ['-t', str(max_duration)] if max_duration else []

    # Pass 1: Read top portion at full resolution in grayscale
    cmd = ['ffmpeg', '-hwaccel', 'cuda', *start_args, *duration_args, '-i', input_path,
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
    num_frames = crop_data.shape[0]
    mem_mb = crop_data.nbytes / 1e6
    print(f"  Loaded {num_frames} frames, top crop {w}x{scan_h} ({mem_mb:.0f}MB)")

    # Detect spot centers: manual coordinates or auto-detection
    manual_spots = opts.get('spots')
    if manual_spots:
        # User-specified spot coordinates
        spot_centers = [(float(y), float(x), 0) for y, x in manual_spots
                        if y < scan_h]  # only spots in the scan region
        print(f"  Using {len(spot_centers)} manually specified spots")
    else:
        # Auto-detect compact bright flickering cores using morphological erosion
        pixel_max = crop_data.max(axis=0)
        pixel_std = crop_data.std(axis=0)
        spots = (pixel_max > bright_thresh) & (pixel_std > std_thresh)
        print(f"  Detection: bright>{bright_thresh}, std>{std_thresh}: {spots.sum()} pixels")

        eroded = binary_erosion(spots, iterations=3)
        labeled_eroded, n_cores = label(eroded)
        print(f"  After erosion: {n_cores} compact cores, {eroded.sum()} pixels")

        spot_centers = []
        for rid in range(1, n_cores + 1):
            ys, xs = np.where(labeled_eroded == rid)
            n_px = len(ys)
            if n_px < 5 or n_px > 5000:
                continue
            span_y = ys.max() - ys.min() + 1
            span_x = xs.max() - xs.min() + 1
            aspect = max(span_y, span_x) / max(1, min(span_y, span_x))
            if aspect > 5:
                continue
            cy, cx = ys.mean(), xs.mean()
            spot_centers.append((cy, cx, n_px))

    if not spot_centers:
        print(f"  No flickering spots detected. Copying input to output.")
        cmd = ['ffmpeg', '-y', '-hwaccel', 'cuda', *start_args, *duration_args,
               '-i', input_path, '-pix_fmt', 'yuv420p',
               '-c:v', 'h264_nvenc', '-rc', 'constqp', '-qp', str(qp),
               '-c:a', 'aac', '-b:a', '192k', '-v', 'error', output_path]
        subprocess.run(cmd, check=True)
        return

    print(f"  Found {len(spot_centers)} spot centers:")
    for i, (cy, cx, npx) in enumerate(spot_centers):
        print(f"    Spot {i}: center ({cy:.0f},{cx:.0f}), {npx} core pixels")

    # Track each spot across frames using peak-finding with smoothing
    search_r = 15  # search radius per frame
    measure_r = 3  # radius for brightness measurement (5x5 window)

    tracked_spots = []  # list of (positions, deltas, target) per spot
    for si, (init_y, init_x, _) in enumerate(spot_centers):
        # Find the brightest frame near this spot (for reference)
        iy, ix = int(init_y), int(init_x)
        iy = np.clip(iy, measure_r, scan_h - measure_r - 1)
        ix = np.clip(ix, measure_r, w - measure_r - 1)
        brightnesses_init = crop_data[:, iy, ix]
        ref_frame = int(np.argmax(brightnesses_init))

        # Track forward and backward from reference frame
        positions = np.zeros((num_frames, 2))
        positions[ref_frame] = [init_y, init_x]

        for direction in [1, -1]:  # forward then backward
            cy, cx = float(init_y), float(init_x)
            start_t = ref_frame + direction
            end_t = num_frames if direction == 1 else -1
            for t in range(start_t, end_t, direction):
                sy0 = max(0, int(cy) - search_r)
                sy1 = min(scan_h, int(cy) + search_r + 1)
                sx0 = max(0, int(cx) - search_r)
                sx1 = min(w, int(cx) + search_r + 1)
                window = gaussian_filter(crop_data[t, sy0:sy1, sx0:sx1], sigma=3.0)
                peak = np.unravel_index(window.argmax(), window.shape)
                new_y, new_x = sy0 + peak[0], sx0 + peak[1]
                cy = 0.7 * cy + 0.3 * new_y
                cx = 0.7 * cx + 0.3 * new_x
                positions[t] = [cy, cx]

        # Smooth positions to remove tracking jitter
        smooth_y = uniform_filter1d(positions[:, 0], size=15)
        smooth_x = uniform_filter1d(positions[:, 1], size=15)

        # Measure per-frame brightness at tracked position (5x5 window)
        center_brightness = np.zeros(num_frames)
        for t in range(num_frames):
            py = np.clip(int(smooth_y[t]), measure_r, scan_h - measure_r - 1)
            px = np.clip(int(smooth_x[t]), measure_r, w - measure_r - 1)
            center_brightness[t] = crop_data[t, py-measure_r:py+measure_r+1,
                                                px-measure_r:px+measure_r+1].mean()

        # Target = global temporal median of brightness measurements
        target = float(np.median(center_brightness))
        deltas = target - center_brightness

        tracked_spots.append((smooth_y, smooth_x, deltas, target))
        print(f"    Spot {si}: brightness {center_brightness.min():.0f}-{center_brightness.max():.0f} → target {target:.0f}, "
              f"max |delta| = {np.abs(deltas).max():.0f}")

    del crop_data

    # Build per-frame correction map (only for the patch around each spot)
    # Gaussian weight with configurable sigma
    patch_r = int(spot_sigma * 3)  # 3-sigma radius
    gy, gx = np.mgrid[-patch_r:patch_r+1, -patch_r:patch_r+1]
    gauss_weight = np.exp(-(gy**2 + gx**2) / (2 * spot_sigma**2)).astype(np.float32)

    # Pass 2: Apply tracked corrections to full-resolution RGB frames
    print(f"  Applying {len(tracked_spots)} tracked spot corrections (sigma={spot_sigma})...")
    frame_size = w * h * 3

    decoder = subprocess.Popen([
        'ffmpeg', '-hwaccel', 'cuda', *start_args, *duration_args, '-i', input_path,
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-v', 'error', '-'
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    encoder = subprocess.Popen([
        'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{w}x{h}', '-r', str(info['fps']), '-i', '-',
        *start_args, *duration_args, '-i', input_path,
        '-map', '0:v', '-map', '1:a',
        '-pix_fmt', 'yuv420p',
        '-c:v', 'h264_nvenc', '-rc', 'constqp', '-qp', str(qp), '-preset', 'p4',
        '-c:a', 'aac', '-b:a', '192k', '-v', 'error', output_path
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    idx = 0
    t0 = time.time()
    while True:
        raw = decoder.stdout.read(frame_size)
        if len(raw) < frame_size:
            break
        if idx < num_frames:
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()
            for smooth_y, smooth_x, deltas, _ in tracked_spots:
                delta = deltas[idx]
                if abs(delta) < 1.0:
                    continue
                cy = int(smooth_y[idx])
                cx = int(smooth_x[idx])
                # Compute patch bounds (clipped to frame)
                py0 = max(0, cy - patch_r)
                py1 = min(h, cy + patch_r + 1)
                px0 = max(0, cx - patch_r)
                px1 = min(w, cx + patch_r + 1)
                # Corresponding slice of gaussian weight
                wy0 = py0 - (cy - patch_r)
                wy1 = gauss_weight.shape[0] - ((cy + patch_r + 1) - py1)
                wx0 = px0 - (cx - patch_r)
                wx1 = gauss_weight.shape[1] - ((cx + patch_r + 1) - px1)
                weight = gauss_weight[wy0:wy1, wx0:wx1]
                # Apply weighted additive delta to all 3 channels
                patch = frame[py0:py1, px0:px1].astype(np.float32)
                patch += delta * weight[:, :, np.newaxis]
                frame[py0:py1, px0:px1] = np.clip(patch, 0, 255).astype(np.uint8)
            encoder.stdin.write(frame.tobytes())
        else:
            encoder.stdin.write(raw)
        idx += 1
        if idx % 30 == 0:
            elapsed = time.time() - t0
            print(f"    {idx}/{num_frames} ({idx/elapsed:.1f} fps)", flush=True)

    try: encoder.stdin.close()
    except: pass
    decoder.wait(); encoder.wait()
    print(f"  Encoded {idx} frames in {time.time()-t0:.1f}s")


def detect_spots(input_path, info, start_time=None, max_duration=None,
                 bright_threshold=150, std_threshold=40):
    """Quick scan for flickering bright spots. Returns True if spots found."""
    h, w = info['height'], info['width']
    scan_h = min(h // 3, 720)

    start_args = ['-ss', str(start_time)] if start_time else []
    duration_args = ['-t', str(min(max_duration or 3, 3))] if True else []

    cmd = ['ffmpeg', '-hwaccel', 'cuda', *start_args, *duration_args, '-i', input_path,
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

    if len(crop_frames) < 5:
        return False

    crop_data = np.stack(crop_frames).astype(np.float32)
    pixel_max = crop_data.max(axis=0)
    pixel_std = crop_data.std(axis=0)
    spots = (pixel_max > bright_threshold) & (pixel_std > std_threshold)

    # Need at least a few clustered spot pixels to be meaningful
    if spots.sum() < 10:
        return False

    from scipy import ndimage as ndi
    labeled, n_regions = ndi.label(spots)
    # Need at least one small region with >2 pixels (true spots are small)
    for rid in range(1, n_regions + 1):
        n_px = (labeled == rid).sum()
        if 2 <= n_px <= 10000:
            return True
    return False


def verify_output(input_path, output_path, info, max_duration=None, start_time=None):
    """Measure ceiling and wall brightness reduction."""
    meas_h = 540
    meas_w = int(info['width'] / info['height'] * meas_h)
    meas_w -= meas_w % 2
    start_args = ['-ss', str(start_time)] if start_time else []
    duration_args = ['-t', str(max_duration)] if max_duration else []
    regions = {
        'ceiling': (10, int(meas_h*0.15), int(meas_w*0.35), int(meas_w*0.65)),
        'wall':    (int(meas_h*0.25), int(meas_h*0.40), int(meas_w*0.30), int(meas_w*0.70)),
    }
    results = {}
    for label, path in [('input', input_path), ('output', output_path)]:
        ss = start_args if label == 'input' else []
        cmd = ['ffmpeg', '-hwaccel', 'cuda', *ss, *duration_args, '-i', path,
               '-vf', f'scale={meas_w}:{meas_h},format=gray',
               '-f', 'rawvideo', '-pix_fmt', 'gray', '-v', 'error', '-']
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        data = {r: [] for r in regions}
        while True:
            raw = proc.stdout.read(meas_w * meas_h)
            if len(raw) < meas_w * meas_h: break
            f = np.frombuffer(raw, dtype=np.uint8).reshape(meas_h, meas_w)
            for r, (y0, y1, x0, x1) in regions.items():
                data[r].append(float(f[y0:y1, x0:x1].mean()))
        proc.wait()
        results[label] = {r: np.array(v) for r, v in data.items()}

    n = min(len(results['input']['ceiling']), len(results['output']['ceiling']))
    summary = {}
    for region in regions:
        inp, out = results['input'][region][:n], results['output'][region][:n]
        trend_i = uniform_filter1d(inp, 30, mode='nearest')
        trend_o = uniform_filter1d(out, 30, mode='nearest')
        det_i, det_o = inp - trend_i, out - trend_o
        osc_i = max(det_i[p::3].mean() for p in range(3)) - min(det_i[p::3].mean() for p in range(3))
        osc_o = max(det_o[p::3].mean() for p in range(3)) - min(det_o[p::3].mean() for p in range(3))
        std_red = (1 - out.std()/inp.std()) * 100 if inp.std() > 0 else 0
        range_red = (1 - (out.max()-out.min())/(inp.max()-inp.min())) * 100 if (inp.max()-inp.min()) > 0 else 0
        osc_red = (1 - osc_o/osc_i) * 100 if osc_i > 0 else 0
        summary[region] = {
            'std_reduction': std_red, 'range_reduction': range_red,
            'osc_reduction': osc_red, 'in_std': inp.std(), 'out_std': out.std(),
            'in_range': inp.max()-inp.min(), 'out_range': out.max()-out.min(),
            'in_osc': osc_i, 'out_osc': osc_o,
        }
        print(f"  {region.upper()}: std {std_red:+.1f}%, range {range_red:+.1f}%, "
              f"3-frame osc {osc_red:+.1f}% ({osc_i:.2f}→{osc_o:.2f})")
    return summary


# ─────────────────────── Approach 1: Running Mean ───────────────────────

def approach_running_mean(row_avgs, opts):
    """Per-row temporal smoothing with running mean baseline."""
    num_frames, meas_h = row_avgs.shape
    window = opts.get('window', 300)
    clamp = opts.get('clamp', 1.30)

    baseline = np.zeros_like(row_avgs)
    for r in range(meas_h):
        baseline[:, r] = uniform_filter1d(row_avgs[:, r], window, mode='nearest')

    safe_avgs = np.maximum(row_avgs, 1.0)
    corrections = baseline / safe_avgs
    corrections = apply_dark_protection(corrections, row_avgs, opts.get('dark_floor', 25))
    corrections = apply_spatial_smoothing(corrections, opts.get('spatial_sigma', 6))
    return np.clip(corrections, 1.0 / clamp, clamp)


# ─────────────────────── Approach 2: FFT Notch ─────────────────────────

def approach_fft_notch(row_avgs, opts):
    """FFT notch filter targeting the exact LED beat frequency."""
    num_frames, meas_h = row_avgs.shape
    fps = opts['fps']
    led_freq = opts.get('led_freq', 100)
    notch_width = opts.get('notch_width', 1.0)

    aliased = led_freq % fps
    if aliased > fps / 2:
        aliased = fps - aliased
    beat_freq = aliased
    print(f"    Beat frequency: {beat_freq:.2f}Hz")

    freqs = np.fft.rfftfreq(num_frames, d=1.0/fps)

    notch_mask = np.ones(len(freqs))
    for h in range(1, 4):
        target = beat_freq * h
        if target > fps / 2: break
        dist = np.abs(freqs - target)
        inner, outer = notch_width * 0.5, notch_width
        notch = np.where(dist <= inner, 0.0,
                np.where(dist <= outer,
                         0.5 * (1 + np.cos(np.pi * (dist - inner) / (outer - inner))), 1.0))
        notch_mask *= notch

    filtered = np.zeros_like(row_avgs)
    for r in range(meas_h):
        spectrum = np.fft.rfft(row_avgs[:, r])
        spectrum *= notch_mask
        filtered[:, r] = np.fft.irfft(spectrum, n=num_frames)

    safe_avgs = np.maximum(row_avgs, 1.0)
    corrections = filtered / safe_avgs
    corrections = apply_dark_protection(corrections, row_avgs, opts.get('dark_floor', 25))
    corrections = apply_spatial_smoothing(corrections, opts.get('spatial_sigma', 6))
    return np.clip(corrections, 0.90, 1.10)


# ──────────────── Approach 3: BCC Color-Distance Weighted ──────────────

def approach_bcc(row_avgs, opts):
    """Color-distance weighted temporal averaging per row (Boris FX style)."""
    num_frames, meas_h = row_avgs.shape
    radius = opts.get('radius', 15)
    sigma = opts.get('sigma', 3.0)

    target = np.zeros_like(row_avgs)
    for t in range(num_frames):
        t0 = max(0, t - radius)
        t1 = min(num_frames, t + radius + 1)
        current = row_avgs[t]
        window_vals = row_avgs[t0:t1]
        diffs = window_vals - current[np.newaxis, :]
        weights = np.exp(-0.5 * (diffs / sigma) ** 2)
        target[t] = (weights * window_vals).sum(axis=0) / weights.sum(axis=0)

    safe_avgs = np.maximum(row_avgs, 1.0)
    corrections = target / safe_avgs
    corrections = apply_spatial_smoothing(corrections, opts.get('spatial_sigma', 6))
    return np.clip(corrections, 0.85, 1.15)


# ──────────────── Approach 4: Physical LED Model ───────────────────────

def approach_physical_model(row_avgs, opts):
    """Fitted LED waveform + rolling shutter model."""
    num_frames, meas_h = row_avgs.shape
    fps = opts['fps']
    readout_s = opts.get('readout_ms', 15.0) / 1000.0
    exposure_s = 1.0 / fps

    fit_rows = slice(10, int(meas_h * 0.15))
    fit_data = row_avgs[:, fit_rows]
    detrended = np.zeros_like(fit_data)
    for r in range(fit_data.shape[1]):
        trend = uniform_filter1d(fit_data[:, r], 30, mode='nearest')
        detrended[:, r] = fit_data[:, r] / np.maximum(trend, 1.0)
    mean_osc = detrended.mean(axis=1)

    def led_model(t, amp, exp, ph):
        raw = np.abs(np.cos(2 * np.pi * 100.0 * t + ph)) ** exp
        return amp * (raw - raw.mean())

    def sim_frame(fi, amp, exp, ph):
        t_frame = fi / fps
        t_starts = t_frame + np.arange(meas_h) * readout_s / meas_h
        n_samp = max(20, int(exposure_s * 2000))
        dt = exposure_s / n_samp
        mod = np.zeros(meas_h)
        for k in range(n_samp):
            mod += led_model(t_starts + k * dt, amp, exp, ph)
        return 1.0 + mod / n_samp

    best_cost, best_params = np.inf, None
    for phase_init in np.linspace(0, np.pi, 12, endpoint=False):
        def cost(params):
            a, e, p = params
            if a < 0 or e < 0.5 or e > 4.0: return 1e10
            sim_mean = np.array([sim_frame(fi, a, e, p)[fit_rows].mean()
                                 for fi in range(num_frames)])
            return np.sum((mean_osc - sim_mean) ** 2)

        res = minimize(cost, [0.05, 1.5, phase_init], method='Nelder-Mead',
                       options={'maxiter': 500, 'xatol': 1e-5, 'fatol': 1e-10})
        if res.fun < best_cost:
            best_cost, best_params = res.fun, res.x

    amp, exp, phase = abs(best_params[0]), best_params[1], best_params[2]
    print(f"    Fitted: amplitude={amp:.4f}, exponent={exp:.2f}, phase={np.degrees(phase):.1f} deg")

    corrections = np.ones((num_frames, meas_h), dtype=np.float32)
    for fi in range(num_frames):
        corrections[fi] = 1.0 / sim_frame(fi, amp, exp, phase)

    corrections = apply_dark_protection(corrections, row_avgs, opts.get('dark_floor', 25))
    corrections = apply_spatial_smoothing(corrections, opts.get('spatial_sigma', 4))
    return np.clip(corrections, 0.90, 1.10)


# ──────────────── Approach 5: Hybrid (FFT + Running Mean) ──────────────

def approach_hybrid(row_avgs, opts):
    """FFT notch for LED beat + running mean for broader drift."""
    num_frames, meas_h = row_avgs.shape
    fps = opts['fps']
    window = opts.get('window', 300)
    clamp = opts.get('clamp', 1.30)
    led_freq = opts.get('led_freq', 100)
    notch_width = opts.get('notch_width', 1.0)

    aliased = led_freq % fps
    if aliased > fps / 2: aliased = fps - aliased
    freqs = np.fft.rfftfreq(num_frames, d=1.0/fps)
    notch_mask = np.ones(len(freqs))
    for h in range(1, 4):
        target = aliased * h
        if target > fps / 2: break
        dist = np.abs(freqs - target)
        inner, outer = notch_width * 0.5, notch_width
        notch = np.where(dist <= inner, 0.0,
                np.where(dist <= outer,
                         0.5 * (1 + np.cos(np.pi * (dist - inner) / (outer - inner))), 1.0))
        notch_mask *= notch

    fft_filtered = np.zeros_like(row_avgs)
    for r in range(meas_h):
        spectrum = np.fft.rfft(row_avgs[:, r])
        spectrum *= notch_mask
        fft_filtered[:, r] = np.fft.irfft(spectrum, n=num_frames)

    safe_avgs = np.maximum(row_avgs, 1.0)
    fft_corr = fft_filtered / safe_avgs

    smooth_baseline = np.zeros_like(fft_filtered)
    for r in range(meas_h):
        smooth_baseline[:, r] = uniform_filter1d(fft_filtered[:, r], window, mode='nearest')
    smooth_corr = smooth_baseline / np.maximum(fft_filtered, 1.0)

    corrections = fft_corr * smooth_corr
    corrections = apply_dark_protection(corrections, row_avgs, opts.get('dark_floor', 25))
    corrections = apply_spatial_smoothing(corrections, opts.get('spatial_sigma', 6))
    return np.clip(corrections, 1.0 / clamp, clamp)


# ──────────────── Approach 6: Global + Row ─────────────────────────────

def approach_global_row(row_avgs, opts):
    """Global per-frame brightness normalization + per-row residual."""
    num_frames, meas_h = row_avgs.shape
    window = opts.get('window', 300)
    clamp = opts.get('clamp', 1.30)

    ref_end = meas_h // 2
    ref_avgs = row_avgs[:, :ref_end].mean(axis=1)
    ref_baseline = uniform_filter1d(ref_avgs, window, mode='nearest')
    global_corr = ref_baseline / np.maximum(ref_avgs, 1.0)

    corrected_avgs = row_avgs * global_corr[:, np.newaxis]

    row_window = 9
    row_corrections = np.ones_like(corrected_avgs)
    for r in range(meas_h):
        baseline = uniform_filter1d(corrected_avgs[:, r], row_window, mode='nearest')
        row_corrections[:, r] = baseline / np.maximum(corrected_avgs[:, r], 1.0)

    corrections = global_corr[:, np.newaxis] * row_corrections
    corrections = apply_dark_protection(corrections, row_avgs, opts.get('dark_floor', 25))
    corrections = apply_spatial_smoothing(corrections, opts.get('spatial_sigma', 6))
    return np.clip(corrections, 1.0 / clamp, clamp)


# ──────────── Approach 7: Per-Pixel Temporal Smooth (True BCC) ─────────

def approach_pixel_smooth(pixel_data, row_avgs, opts):
    """Per-pixel color-distance weighted temporal averaging (true BCC style)."""
    num_frames, meas_h, meas_w = pixel_data.shape
    radius = opts.get('radius', 15)
    sigma = opts.get('pixel_sigma', 5.0)
    dark_floor = opts.get('dark_floor', 25)

    corrections = np.ones((num_frames, meas_h, meas_w), dtype=np.float32)

    for t in range(num_frames):
        t0 = max(0, t - radius)
        t1 = min(num_frames, t + radius + 1)

        current = pixel_data[t].astype(np.float32)
        window = pixel_data[t0:t1].astype(np.float32)

        diffs = window - current[np.newaxis, :, :]
        weights = np.exp(-0.5 * (diffs / sigma) ** 2)
        target = (weights * window).sum(axis=0) / weights.sum(axis=0)

        safe_current = np.maximum(current, 1.0)
        corr = target / safe_current

        if dark_floor > 0:
            bright_threshold = dark_floor + 20
            dp_weight = np.clip(
                (current - dark_floor) / (bright_threshold - dark_floor), 0.0, 1.0)
            corr = 1.0 + (corr - 1.0) * dp_weight

        corr = gaussian_filter(corr, sigma=2.0)
        corrections[t] = np.clip(corr, 0.85, 1.15)

        if (t + 1) % 60 == 0:
            print(f"    Frame {t+1}/{num_frames}", flush=True)

    mem_mb = corrections.nbytes / 1e6
    print(f"    2D corrections: {corrections.shape} ({mem_mb:.0f}MB)")
    return corrections


# ──────────── Approach 8: Temporal Median (aggressive) ─────────────────

def _compute_temporal_median_correction(pixel_data, t, radius, dark_floor):
    """Compute a single frame's 2D correction from the temporal median window."""
    num_frames = pixel_data.shape[0]
    t0 = max(0, t - radius)
    t1 = min(num_frames, t + radius + 1)

    current = pixel_data[t].astype(np.float32)
    window = pixel_data[t0:t1].astype(np.float32)

    target = _fast_median(window, axis=0)

    safe_current = np.maximum(current, 1.0)
    corr = target / safe_current

    if dark_floor > 0:
        bright_threshold = dark_floor + 20
        dp_weight = np.clip(
            (current - dark_floor) / (bright_threshold - dark_floor), 0.0, 1.0)
        corr = 1.0 + (corr - 1.0) * dp_weight

    corr = gaussian_filter(corr, sigma=2.0)
    return np.clip(corr, 0.80, 1.20).astype(np.float32)


def approach_temporal_median(row_avgs, opts):
    """Temporal median filter — fully streaming (no pixel_data needed)."""
    return {'mode': 'temporal_median_streaming', 'opts': opts}


def approach_temporal_median_batch(pixel_data, row_avgs, opts):
    """Temporal median filter — batch mode (stores all corrections in memory).

    Only suitable for shorter videos where corrections fit in RAM.
    """
    num_frames, meas_h, meas_w = pixel_data.shape
    radius = opts.get('radius', 2)
    dark_floor = opts.get('dark_floor', 25)

    corrections = np.ones((num_frames, meas_h, meas_w), dtype=np.float16)

    for t in range(num_frames):
        corrections[t] = _compute_temporal_median_correction(
            pixel_data, t, radius, dark_floor)

        if (t + 1) % 60 == 0:
            print(f"    Frame {t+1}/{num_frames}", flush=True)

    mem_mb = corrections.nbytes / 1e6
    print(f"    2D corrections: {corrections.shape} ({mem_mb:.0f}MB)")
    return corrections


# ────── Approach 9: Spot Replace (full-res targeted bulb deflicker) ──────

def approach_spot_replace(pixel_data, row_avgs, opts):
    """Full-resolution targeted deflicker for small flickering light sources."""
    return {'mode': 'spot_replace', 'opts': opts}


# ─────────────────────────── Main runner ───────────────────────────────

APPROACHES = {
    'running-mean':    ('Running temporal baseline (window-frame avg per row)', approach_running_mean, False),
    'fft-notch':       ('FFT notch filter at LED beat frequency', approach_fft_notch, False),
    'bcc':             ('Color-distance weighted temporal avg (per-row)', approach_bcc, False),
    'physical-model':  ('Fitted LED waveform + rolling shutter model', approach_physical_model, False),
    'hybrid':          ('FFT notch + running mean combination', approach_hybrid, False),
    'global-row':      ('Global per-frame normalization + per-row residual', approach_global_row, False),
    'pixel-smooth':    ('Per-pixel color-distance weighted temporal smooth', approach_pixel_smooth, True),
    'temporal-median': ('Temporal median filter (whole-frame)', approach_temporal_median, False),
    'spot-replace':    ('Full-res targeted bulb/filament deflicker', approach_spot_replace, True),
}


def parse_opts(argv):
    opts = {
        'qp': 10, 'start': None, 'duration': None,
        'dark_floor': 25, 'spatial_sigma': 6,
        'window': 300, 'clamp': 1.30, 'radius': 15, 'sigma': 3.0,
        'pixel_sigma': 5.0, 'notch_width': 1.0, 'readout_ms': 15.0, 'led_freq': 100,
        'bright_threshold': 150, 'std_threshold': 40, 'pad': 30,
        'spot_sigma': 8, 'spots': None,
    }
    for arg in argv:
        if '=' in arg:
            key, val = arg.lstrip('-').replace('-', '_').split('=', 1)
            if key in ('qp', 'dark_floor', 'spatial_sigma', 'window', 'radius',
                        'led_freq', 'bright_threshold', 'std_threshold', 'pad',
                        'spot_sigma'):
                opts[key] = int(val)
            elif key in ('start', 'duration', 'clamp', 'sigma', 'pixel_sigma',
                         'notch_width', 'readout_ms'):
                opts[key] = float(val)
            elif key == 'spots':
                # Parse Y1,X1,Y2,X2,... into list of (y, x) tuples
                coords = [int(c) for c in val.split(',')]
                opts['spots'] = [(coords[i], coords[i+1]) for i in range(0, len(coords), 2)]
    return opts


def run_approach(name, desc, func, needs_pixels, input_path, output_path, info,
                 row_avgs, meas_h, opts, pixel_data=None):
    print(f"\n{'='*70}")
    print(f"  APPROACH: {name}")
    print(f"  {desc}")
    print(f"{'='*70}")

    t0 = time.time()
    if needs_pixels:
        result = func(pixel_data, row_avgs, opts)
        del pixel_data  # free ~8GB before apply phase
    else:
        result = func(row_avgs, opts)

    print(f"  Applying to video...")
    if isinstance(result, dict) and result.get('mode') == 'temporal_median_streaming':
        apply_temporal_median_streaming(
            input_path, output_path, info, result['opts'])
    elif isinstance(result, dict) and result.get('mode') == 'spot_replace':
        apply_spot_replace_to_video(input_path, output_path, info, opts)
    elif isinstance(result, np.ndarray) and result.ndim == 3:
        corrections = result
        dev = corrections - 1.0
        print(f"  Corrections: {corrections.min():.4f}x to {corrections.max():.4f}x, "
              f"RMS={np.sqrt((dev**2).mean())*100:.2f}%")
        apply_2d_corrections_to_video(input_path, output_path, info, corrections,
                                      opts['qp'], opts['duration'], opts.get('start'))
    else:
        corrections = result
        dev = corrections - 1.0
        print(f"  Corrections: {corrections.min():.4f}x to {corrections.max():.4f}x, "
              f"RMS={np.sqrt((dev**2).mean())*100:.2f}%")
        apply_corrections_to_video(input_path, output_path, info, corrections, meas_h,
                                   opts['qp'], opts['duration'], opts.get('start'))

    print(f"  Verifying...")
    summary = verify_output(input_path, output_path, info, opts['duration'], opts.get('start'))
    elapsed = time.time() - t0
    print(f"  Total time: {elapsed:.1f}s")
    return summary


def resolve_auto(input_path, info, opts):
    """Auto-detect: spot-replace if flickering spots found, else temporal-median."""
    print(f"  Auto-detecting video type...")
    has_spots = detect_spots(
        input_path, info, opts.get('start'), opts.get('duration'),
        opts.get('bright_threshold', 150), opts.get('std_threshold', 40))
    if has_spots:
        print(f"  Detected flickering bright spots → using spot-replace")
        return 'spot-replace'
    else:
        print(f"  No spots detected → using temporal-median (whole-frame)")
        return 'temporal-median'


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        print("\nAvailable approaches:")
        for name, (desc, _, _) in APPROACHES.items():
            print(f"  {name:20s} -- {desc}")
        print(f"  {'auto':20s} -- Auto-detect best approach")
        print(f"  {'all':20s} -- Run all approaches for comparison")
        sys.exit(1)

    approach = sys.argv[1]
    input_path = sys.argv[2]
    output_path = sys.argv[3]
    opts = parse_opts(sys.argv[4:])

    if not os.path.exists(input_path):
        print(f"Input not found: {input_path}")
        sys.exit(1)

    info = get_video_info(input_path)
    opts['fps'] = info['fps']
    print(f"Input: {input_path}")
    print(f"  {info['width']}x{info['height']} @ {info['fps']:.2f}fps, {info['duration']:.1f}s")
    if opts['start']:
        print(f"  Start: {opts['start']}s")
    if opts['duration']:
        print(f"  Duration: {opts['duration']}s")

    # Resolve auto mode
    if approach == 'auto':
        approach = resolve_auto(input_path, info, opts)

    # Apply approach-specific defaults (only if user didn't override)
    user_args = set()
    for arg in sys.argv[4:]:
        if '=' in arg:
            user_args.add(arg.lstrip('-').replace('-', '_').split('=', 1)[0])
    if approach == 'temporal-median' and 'radius' not in user_args:
        opts['radius'] = 2
    elif approach == 'spot-replace' and 'radius' not in user_args:
        opts['radius'] = 150  # large window to stabilize slow-cycling bulbs

    # Skip row measurement for temporal-median (streaming handles its own data)
    row_avgs, meas_h, meas_w = None, 0, 0
    if approach != 'temporal-median':
        print(f"\nMeasuring per-row brightness...")
        row_avgs, meas_h, meas_w = measure_row_brightness(
            input_path, info, opts['duration'], opts.get('start'))

    # Check if any approach needs pixel data
    pixel_data = None
    needs_any_pixels = False
    if approach == 'all':
        needs_any_pixels = any(px for _, _, px in APPROACHES.values())
    elif approach in APPROACHES:
        needs_any_pixels = APPROACHES[approach][2]

    if needs_any_pixels:
        print(f"\nLoading all frames for per-pixel approach...")
        pixel_data, _, _ = read_all_frames(
            input_path, info, opts['duration'], opts.get('start'))

    if approach == 'all':
        os.makedirs(output_path, exist_ok=True)
        results = {}
        for name, (desc, func, needs_px) in APPROACHES.items():
            out = os.path.join(output_path, f'{name}.mp4')
            results[name] = run_approach(name, desc, func, needs_px,
                                         input_path, out, info,
                                         row_avgs, meas_h, opts, pixel_data)

        print(f"\n{'='*70}")
        print(f"  COMPARISON SUMMARY")
        print(f"{'='*70}")
        print(f"  {'Approach':<20} | {'Ceil std%':>9} | {'Ceil rng%':>9} | {'Ceil osc%':>9} | "
              f"{'Wall std%':>9} | {'Wall rng%':>9} | {'Wall osc%':>9}")
        print(f"  {'-'*20}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}")
        for name, summary in results.items():
            c, w = summary['ceiling'], summary['wall']
            print(f"  {name:<20} | {c['std_reduction']:>+9.1f} | {c['range_reduction']:>+9.1f} | "
                  f"{c['osc_reduction']:>+9.1f} | {w['std_reduction']:>+9.1f} | "
                  f"{w['range_reduction']:>+9.1f} | {w['osc_reduction']:>+9.1f}")

    elif approach in APPROACHES:
        desc, func, needs_px = APPROACHES[approach]
        run_approach(approach, desc, func, needs_px, input_path, output_path, info,
                     row_avgs, meas_h, opts, pixel_data)
        del pixel_data
    else:
        print(f"Unknown approach: {approach}")
        print(f"Available: {', '.join(APPROACHES.keys())}, auto, all")
        sys.exit(1)


if __name__ == '__main__':
    main()
