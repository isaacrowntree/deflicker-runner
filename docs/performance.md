# Performance Guide

## Pipeline Stages

Each deflicker run has three stages:
1. **Measure** — Read and analyze video frames (I/O bound)
2. **Compute** — Calculate correction factors (CPU bound)
3. **Apply** — Read full-res frames, apply corrections, encode output (I/O + CPU)

## Current Performance (4K 59.94fps, RTX GPU)

| Stage | Operation | Speed | Bottleneck |
|-------|-----------|-------|------------|
| Measure | Read 540p grayscale | ~200 fps | CUDA decode |
| Compute (temporal-median) | Per-pixel median r=2 | ~40 fps | np.median |
| Compute (running-mean) | Per-row uniform_filter1d | ~1000 fps | CPU (trivial) |
| Apply (1D) | Interpolate + multiply | ~20 fps | Full-frame float conversion |
| Apply (2D) | cv2.resize + multiply | ~20 fps | cv2.resize + float conversion |
| Apply (2D, scipy) | scipy.zoom + multiply | ~4 fps | scipy.ndimage.zoom |
| Apply (spot) | Per-box delta addition | ~8 fps | Float conversion of top rows |
| Encode | NVENC h264 | ~100 fps | GPU encoder |

## Key Optimization: cv2.resize vs scipy.ndimage.zoom

The 2D apply stage upscales correction maps from 540p to 4K every frame. Switching from `scipy.ndimage.zoom` to `cv2.resize` provides a **96-211x speedup**:

| Method | Time per frame | FPS equivalent |
|--------|---------------|----------------|
| cv2.resize (INTER_LINEAR) | 0.4-0.9ms | 1100-2500 fps |
| scipy.ndimage.zoom (order=1) | 83ms | 12 fps |

The outputs differ by max 0.05 (mean 0.007), which is imperceptible given corrections are ~2%.

If cv2 is not installed, the code falls back to scipy automatically.

## Key Optimization: Per-box Delta Storage

The spot-replace pipeline previously allocated a full-frame delta array:
```
301 frames x 720 rows x 3840 cols x 4 bytes = 3.2 GB
```

Most of this was zeros — only the bounding box pixels have non-zero deltas. The optimized version stores deltas per-box:
```
2 boxes x 301 frames x ~60 rows x ~100 cols x 4 bytes = ~50 MB
```

This is a **64x memory reduction** with no quality difference.

## Key Optimization: Partial Float Conversion

For spot-replace apply, the old code converted the entire 4K frame to float32:
```python
frame = frame.reshape(h, w, 3).astype(np.float32)  # 24MB → 96MB
```

The optimized version only converts the top scan_h rows where deltas are applied:
```python
top = frame[:scan_h].astype(np.float32)  # 8MB → 32MB (1/3 of frame)
```

## Future Optimization Opportunities

### CuPy GPU Acceleration

For large temporal radii (r>5), `np.median` becomes the bottleneck. CuPy provides 89-433x speedup for GPU median:

```python
import cupy as cp
gpu_window = cp.asarray(window)
target = cp.median(gpu_window, axis=0).get()
```

This is not implemented by default because r=2 is already fast enough (~41 fps).

### Pre-computed Correction Maps

For the temporal-median compute stage, all frame windows overlap. A rolling-window implementation could avoid redundant median computations. However, numpy's median is not easily incrementalized, so this would require a custom sorting-based approach.

### NVENC Direct Integration

Currently frames are decoded to CPU RAM, processed, then encoded from CPU RAM. Direct GPU decode → process → encode would eliminate two memory copies per frame. This would require CUDA kernels for the correction math.

## Benchmarking

Run the built-in benchmark:

```bash
python3 test_deflicker.py benchmark
```

This measures:
- cv2 vs scipy upscale speed
- Temporal median computation rate
- Full pipeline throughput
