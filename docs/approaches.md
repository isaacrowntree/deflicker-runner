# Approaches In Depth

## Overview

All approaches share the same pipeline:
1. Measure brightness (per-row at 540p, or full-resolution for spot-replace)
2. Compute correction factors using the chosen algorithm
3. Apply corrections with CUDA decode / NVENC encode
4. Verify results on ceiling and wall regions

The key difference is **how corrections are computed**.

## Recommended Approaches

### temporal-median (recommended for whole-frame)

**How it works:** For each pixel at 540p, takes the median of a 5-frame temporal window (radius=2). This completely eliminates any oscillation shorter than 5 frames. The correction map is bilinearly upscaled to 4K using cv2.resize.

**Why it's best:** The LED flicker has a 3-frame cycle. A 5-frame median captures at least one full cycle, so the median is always the "correct" (un-flickered) brightness. No tuning needed — it just works.

**Parameters:**
- `--radius=2` — 5-frame window (default, optimal for 3-frame LED cycle)
- `--dark-floor=25` — Don't correct very dark areas (noise-dominated)

**Performance:** ~40 fps compute, ~20+ fps apply (with cv2)

```bash
python3 deflicker.py temporal-median input.MP4 output.MP4 --radius=2
```

### spot-replace (recommended for small light sources)

**How it works:** Scans the top third of each frame at native 4K resolution. Detects bright pixels (>150) with high temporal std (>40) — these are the flickering filaments. Builds padded bounding boxes around each cluster, computes temporal median within each box, and applies as an additive delta with per-frame tracking masks.

**Why it's needed:** At 540p, a 2-pixel filament becomes sub-pixel. Only full-resolution detection can find these features.

**Parameters:**
- `--bright-threshold=150` — Min pixel brightness to detect as a spot
- `--std-threshold=40` — Min temporal std to consider as flickering
- `--radius=2` — Temporal radius for median computation
- `--pad=30` — Padding around each detected spot

**Memory optimization:** Uses per-box delta arrays (~50MB) instead of a full-frame array (~3.2GB).

```bash
python3 deflicker.py spot-replace input.MP4 output.MP4 --start=128 --duration=10
```

## Other Approaches

### running-mean

Per-row running temporal mean over a large window (default 300 frames = ~5s). Good general-purpose deflicker. Correction = baseline / actual. The large window averages out the LED cycle while tracking camera movement. 1D corrections (per-row) are interpolated to full height.

Good for: when you need fast processing and don't need per-pixel precision.

### pixel-smooth (true BCC)

Per-pixel color-distance weighted temporal averaging. For each pixel, averages across nearby frames weighted by brightness similarity. Similar brightness → high weight → averaged (flicker removed). Different brightness → low weight → preserved (motion/scene changes kept).

Good for: clips with scene changes, camera cuts, or significant motion where temporal-median might blur transitions.

### bcc

Per-row version of pixel-smooth. Same color-distance weighted averaging but operating on row averages instead of individual pixels. Faster but less precise.

Good for: quick approximation of BCC-style deflicker.

### fft-notch

FFT notch filter targeting the exact aliased beat frequency (19.88Hz for 100Hz LED at 59.94fps). Only removes the LED oscillation — everything else is preserved. Very precise but only corrects ~2% amplitude.

Good for: when you need surgical precision and the flicker is purely LED-driven with no camera movement drift.

### physical-model

Fits a physical model: LED waveform L(t) = 1 + A * (|cos(2pi*100*t+ph)|^c - mean) combined with rolling shutter timing. Uses Nelder-Mead optimization to fit amplitude, exponent, and phase from bright ceiling rows. Then computes exact corrections for all rows and frames.

Good for: research, understanding the physics. Fragile in practice — requires good initial data.

### global-row

Two-stage: (1) normalizes each frame to the running mean brightness, (2) per-row residual corrections with a short window. Separates global frame-level flicker from per-row rolling shutter banding.

Good for: when global frame brightness varies more than per-row banding (uncommon in practice).

### hybrid

FFT notch + running mean in sequence. In practice, worse than either alone because the FFT stage can introduce ringing artifacts that the running mean then amplifies.

**Not recommended for production use.**

## Comparison Matrix

| Approach | Correction Type | Speed | Quality | Handles Motion | Handles Spots |
|----------|----------------|-------|---------|---------------|---------------|
| temporal-median | 2D per-pixel | Fast | Best | OK (r=2) | No |
| spot-replace | Full-res per-box | Medium | Best (spots) | Yes (tracking) | Yes |
| running-mean | 1D per-row | Fastest | Good | OK | No |
| pixel-smooth | 2D per-pixel | Slow | Very good | Yes | No |
| bcc | 1D per-row | Medium | Good | Yes | No |
| fft-notch | 1D per-row | Fast | Precise (2%) | N/A | No |
| physical-model | 1D per-row | Slow | Variable | N/A | No |
| global-row | 1D per-row | Fast | OK | OK | No |
| hybrid | 1D per-row | Medium | Poor | N/A | No |
