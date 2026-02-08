# Diagnosing LED Flicker

Before fixing flicker, it's important to understand what type you're dealing with. Different flicker types need different approaches.

## Step 1: Run the Diagnostic Tool

```bash
python3 diagnose.py input.MP4
```

This runs three tests:
1. **Spatial banding check** — Are there horizontal brightness bands within each frame?
2. **Temporal beating check** — Do different vertical regions pulse in sync or with offsets?
3. **Row profile visualization** — Saves diagnostic images to `tmp/`

## Step 2: Identify the Flicker Type

### Whole-frame flicker (most common)

**What you see:** The entire frame pulses brighter/darker every few frames. Walls, ceilings, and dark surfaces show it most clearly. The bright LED panels themselves look fine (they're saturated).

**Diagnostic signs:**
- Row profiles are stable between frames (cross-correlation > 0.8)
- Different vertical regions pulse with slightly different phases (rolling shutter offset)
- Frame-to-frame brightness variation of 1-3%
- 3-frame repeating pattern visible in temporal traces

**Physics:** 100Hz LED PWM aliases to ~20Hz at 59.94fps. This creates a 3-frame beat cycle where each frame captures a different phase of the LED cycle. The rolling shutter adds a vertical phase gradient — top rows see a slightly different phase than bottom rows.

**Best approach:** `temporal-median` with `--radius=2`

```bash
python3 deflicker.py temporal-median input.MP4 output.MP4 --radius=2
```

### Spot flicker

**What you see:** Small bright light sources (filament bulbs, fairy lights, candles) visibly flicker on/off while the rest of the frame is stable.

**Diagnostic signs:**
- Bright pixels (>150) with high temporal std (>40) concentrated in small clusters
- Typically in the top portion of the frame (ceiling-mounted lights)
- Features are very small: 2-5 pixels at 4K resolution

**Physics:** Same LED PWM as whole-frame, but the light source is small enough that it doesn't illuminate large surfaces. The flickering is concentrated in the point source itself.

**Best approach:** `spot-replace` (works at native 4K resolution)

```bash
python3 deflicker.py spot-replace input.MP4 output.MP4
```

**Why not temporal-median?** Standard approaches measure at 540p where these features are sub-pixel. spot-replace works at native resolution to catch tiny features.

### Mixed flicker

**What you see:** Both whole-frame pulsing AND individual flickering light sources.

**Best approach:** Run both in sequence:
```bash
# First fix whole-frame
python3 deflicker.py temporal-median input.MP4 intermediate.MP4

# Then fix spots on the intermediate
python3 deflicker.py spot-replace intermediate.MP4 output.MP4
```

Or use `auto` which will pick the dominant type:
```bash
python3 deflicker.py auto input.MP4 output.MP4
```

## Step 3: Quick Visual Check

After running the diagnostic, check the saved images:

- `tmp/diagnose_row_profiles.png` — Raw and detrended row brightness profiles
  - **Stable overlapping lines** = scene content, not banding
  - **Shifting sinusoidal patterns** = rolling shutter banding
- `tmp/diagnose_temporal_traces.png` — Brightness traces at different vertical positions
  - **All traces in sync** = global frame beating
  - **Phase-shifted traces** = rolling shutter phase offsets

## Common Scenarios

| Scenario | Flicker Type | Approach |
|----------|-------------|----------|
| Dance floor with overhead LED panels | Whole-frame | `temporal-median` |
| Wedding venue with fairy lights | Spot | `spot-replace` |
| Conference room with LED ceiling tiles | Whole-frame | `temporal-median` |
| Restaurant with Edison bulbs | Spot | `spot-replace` |
| Concert with mixed LED wash + spots | Mixed | `temporal-median` then `spot-replace` |
| Outdoor with no LED lights | None | No correction needed |

## Verification

After applying corrections, the tool automatically measures:

- **Std reduction** — How much the brightness variation decreased
- **Range reduction** — How much the min-max brightness range decreased
- **3-frame oscillation reduction** — How much the specific LED beat pattern decreased

Good results look like:
- 50%+ std reduction
- 70%+ 3-frame oscillation reduction
- Visual: smooth brightness on walls/ceiling with no visible pulsing
