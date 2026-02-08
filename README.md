# Deflicker Runner

Remove LED PWM flicker from video footage shot under overhead LED lights with rolling shutter cameras.

## The Problem

LED panels pulse at 100Hz (50Hz mains x2). Rolling shutter cameras at 59.94fps capture different slices of the LED cycle per frame, creating a visible ~20Hz brightness oscillation. This manifests as:

- **Whole-frame pulsing** on walls, ceilings, and dark surfaces reflecting LED light
- **Spot flickering** on small filament bulbs, fairy lights, and point sources

The oscillation is only ~2% amplitude, but at 20Hz it's clearly perceptible to the human eye.

## Quick Start

```bash
# Auto-detect flicker type and fix (recommended)
python3 deflicker.py auto input.MP4 output.MP4

# Process a specific time range
python3 deflicker.py temporal-median input.MP4 output.MP4 --start=30 --duration=10

# Fix small flickering bulbs
python3 deflicker.py spot-replace input.MP4 output.MP4

# Diagnose before fixing
python3 diagnose.py input.MP4
```

## Approaches

| Approach | Best For | How It Works |
|----------|----------|-------------|
| **`temporal-median`** | Whole-frame LED flicker | Per-pixel temporal median at 540p, upscaled to 4K. Eliminates 3-frame LED cycle entirely. |
| **`spot-replace`** | Small filament bulbs | Full-resolution detection of bright flickering spots + per-box temporal median replacement. |
| **`running-mean`** | General purpose | Per-row running temporal mean baseline. Good balance of speed and quality. |
| **`pixel-smooth`** | Motion-preserving | Per-pixel BCC-style weighted average. Preserves motion and scene changes. |
| **`bcc`** | Scene changes | Per-row color-distance weighted average. Good when cuts are present. |
| **`fft-notch`** | Precise frequency removal | FFT notch filter at exact LED beat frequency (~19.88Hz). Subtle ~2% correction. |
| **`physical-model`** | Physics-based | Fits LED waveform + rolling shutter timing model. Most theoretically precise. |
| **`global-row`** | Global brightness variation | Two-stage: global normalization + per-row residual. |
| **`hybrid`** | Experimental | FFT notch + running mean. Not recommended — can introduce artifacts. |

For most videos, use `auto` or `temporal-median`.

## Results

### Whole-frame flicker (C1608, temporal-median r=2)

| Region | Std Reduction | Range Reduction | 3-Frame Oscillation |
|--------|--------------|-----------------|---------------------|
| Ceiling | 57% | 58% | 85% removed |
| Wall | 66% | 58% | 76% removed |

### Spot flicker (C1595, spot-replace r=2)
Both filament bulbs detected and corrected at native 4K resolution.

## Requirements

- Python 3.8+
- NumPy, SciPy
- OpenCV (optional, 96x faster 2D upscale — falls back to SciPy)
- ffmpeg with CUDA hwaccel and NVENC encoder
- ffprobe

## Configuration

All approaches are defined in `presets.yml` with their parameters, descriptions, and use cases. CLI arguments override preset defaults.

See `python3 deflicker.py --help` for all options.

## Testing

```bash
# Generate reference data (run once)
python3 test_deflicker.py generate

# Verify corrections match reference
python3 test_deflicker.py verify

# Benchmark performance
python3 test_deflicker.py benchmark
```

## Use as Claude Code Skill

This project includes a `SKILL.md` that enables Claude Code to use it as a skill. When invoked, Claude can:

1. Diagnose flicker type (whole-frame vs spot)
2. Select the best approach
3. Process video clips
4. Verify results

## License

MIT
