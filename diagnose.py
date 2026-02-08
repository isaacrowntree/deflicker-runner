#!/usr/bin/env python3
"""
Diagnose whether the flicker is rolling-shutter banding or frame-rate beating.

Test 1: SPATIAL BANDING CHECK
  For each frame, compute per-row brightness. If rolling shutter, rows will
  show a sinusoidal brightness pattern (some rows bright, some dark) that
  shifts position across frames. If frame-rate beating only, all rows in a
  frame should be equally bright/dark.

Test 2: TEMPORAL BEATING CHECK
  Track brightness of a small fixed region across frames. If frame-rate
  beating, the entire region pulses with a consistent beat pattern. Compare
  multiple regions vertically - if they pulse in sync, it's global beating.
  If they pulse with phase offsets, it's rolling shutter.

Test 3: SINGLE-FRAME ROW PROFILE
  Extract a few consecutive frames and plot row-by-row brightness.
  Rolling shutter → sinusoidal profile across rows.
  Frame beating only → flat profile (uniform brightness across rows).
"""
import subprocess, json, sys, os
import numpy as np
import cv2

def get_video_info(path):
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
           '-show_entries', 'stream=r_frame_rate,width,height',
           '-show_entries', 'format=duration', '-of', 'json', path]
    data = json.loads(subprocess.check_output(cmd, stderr=subprocess.DEVNULL))
    s = data['streams'][0]
    num, den = s['r_frame_rate'].split('/')
    return float(num)/float(den), int(s['width']), int(s['height'])

def get_shutter_speed(path):
    """Try to extract shutter speed from video metadata."""
    cmd = ['ffprobe', '-v', 'error', '-show_entries', 'format_tags',
           '-show_entries', 'stream_tags', '-of', 'json', path]
    try:
        data = json.loads(subprocess.check_output(cmd, stderr=subprocess.DEVNULL))
        return data
    except:
        return None

def read_frames(path, n_frames=30, scale_h=540):
    """Read first n_frames as grayscale at scale_h height."""
    fps, ow, oh = get_video_info(path)
    w = int(ow / oh * scale_h)
    w -= w % 2

    cmd = ['ffmpeg', '-hwaccel', 'cuda', '-i', path,
           '-vf', f'scale={w}:{scale_h},format=gray',
           '-f', 'rawvideo', '-pix_fmt', 'gray',
           '-vframes', str(n_frames),
           '-v', 'error', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    frames = []
    fs = w * scale_h
    while len(frames) < n_frames:
        raw = proc.stdout.read(fs)
        if len(raw) < fs:
            break
        frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(scale_h, w))
    proc.wait()
    return frames, w, scale_h, fps

def diagnose(path):
    print(f"=== FLICKER DIAGNOSIS ===")
    print(f"Input: {path}")
    fps, ow, oh = get_video_info(path)
    print(f"Resolution: {ow}x{oh} @ {fps:.2f}fps")
    print(f"Frame period: {1000/fps:.2f}ms")
    print(f"LED 100Hz cycle: 10.00ms")
    print(f"Frames per LED cycle: {fps/100:.3f}")
    print(f"Beat frequency: {abs(fps - 100*(fps//100+1)):.2f}Hz" if fps < 100 else "")
    beat = fps % 100 if fps > 50 else fps % 50
    print(f"Expected beat: ~{100 - fps:.2f}Hz → ~{fps/(100-fps):.1f} frame cycle")

    # Check metadata for shutter speed
    meta = get_shutter_speed(path)
    if meta:
        print(f"\nMetadata (looking for shutter speed):")
        for section in ['format', 'streams']:
            if section in meta:
                items = meta[section] if isinstance(meta[section], list) else [meta[section]]
                for item in items:
                    if 'tags' in item:
                        for k, v in item['tags'].items():
                            if any(x in k.lower() for x in ['shutter', 'exposure', 'speed']):
                                print(f"  {k}: {v}")

    print(f"\nReading 30 frames...")
    frames, w, h, fps = read_frames(path, n_frames=30)
    n = len(frames)
    print(f"Got {n} frames at {w}x{h}")

    os.makedirs('tmp', exist_ok=True)

    # ============================================================
    # TEST 1: Spatial banding within frames
    # ============================================================
    print(f"\n{'='*60}")
    print(f"TEST 1: SPATIAL BANDING (rolling shutter check)")
    print(f"{'='*60}")

    # For each frame, compute per-row average brightness (center 50% of columns)
    col_start = w // 4
    col_end = 3 * w // 4
    row_profiles = []
    for f in frames:
        row_avg = f[:, col_start:col_end].mean(axis=1).astype(np.float64)
        row_profiles.append(row_avg)

    row_profiles = np.array(row_profiles)  # (n_frames, h)

    # Detrend each frame's row profile: subtract smooth trend to isolate banding
    from scipy.ndimage import uniform_filter1d
    banding_profiles = np.zeros_like(row_profiles)
    for i in range(n):
        trend = uniform_filter1d(row_profiles[i], size=h//4, mode='nearest')
        banding_profiles[i] = row_profiles[i] - trend

    # Measure banding amplitude per frame
    banding_amp = banding_profiles.std(axis=1)  # std across rows per frame
    print(f"\nPer-frame banding amplitude (std of detrended row profile):")
    print(f"  Mean: {banding_amp.mean():.2f}")
    print(f"  Range: {banding_amp.min():.2f} to {banding_amp.max():.2f}")

    # Check if banding pattern shifts between frames (rolling shutter signature)
    # Cross-correlate consecutive frame banding profiles
    print(f"\nBanding pattern cross-frame correlation:")
    for i in range(min(6, n-1)):
        corr = np.corrcoef(banding_profiles[i], banding_profiles[i+1])[0, 1]
        print(f"  Frame {i} vs {i+1}: r={corr:.3f}", end="")
        if corr > 0.8:
            print(" (stable pattern → NOT rolling shutter)")
        elif corr < 0.3:
            print(" (shifting pattern → rolling shutter)")
        else:
            print(" (mixed)")

    # ============================================================
    # TEST 2: Temporal beating across regions
    # ============================================================
    print(f"\n{'='*60}")
    print(f"TEST 2: TEMPORAL BEATING (frame-rate sync check)")
    print(f"{'='*60}")

    # Measure brightness at different vertical positions
    strip_h = h // 20  # 5% height strips
    positions = {
        'top (5-10%)': (int(h*0.05), int(h*0.10)),
        'upper (20-25%)': (int(h*0.20), int(h*0.25)),
        'middle (45-50%)': (int(h*0.45), int(h*0.50)),
        'lower (70-75%)': (int(h*0.70), int(h*0.75)),
        'bottom (90-95%)': (int(h*0.90), int(h*0.95)),
    }

    region_traces = {}
    for name, (y0, y1) in positions.items():
        trace = [float(f[y0:y1, col_start:col_end].mean()) for f in frames]
        region_traces[name] = np.array(trace)

    # Check if regions pulse in sync (frame beating) or with offsets (rolling shutter)
    print(f"\nRegion brightness traces (first 12 frames):")
    print(f"  {'Frame':>5}", end="")
    for name in positions:
        print(f" | {name[:12]:>12}", end="")
    print()
    print(f"  {'-'*5}", end="")
    for _ in positions:
        print(f"-+-{'-'*12}", end="")
    print()
    for i in range(min(12, n)):
        print(f"  {i:>5}", end="")
        for name in positions:
            print(f" | {region_traces[name][i]:>12.1f}", end="")
        print()

    # Detrend and compare phases
    print(f"\nDetrended oscillation (subtract 9-frame running mean):")
    detrended = {}
    for name, trace in region_traces.items():
        if len(trace) >= 9:
            trend = uniform_filter1d(trace, 9, mode='nearest')
            detrended[name] = trace - trend
        else:
            detrended[name] = trace - trace.mean()

    # Check sync: correlate detrended traces between regions
    names = list(positions.keys())
    print(f"\n  Cross-correlation of detrended oscillations:")
    print(f"  {'':>14}", end="")
    for n2 in names:
        print(f" {n2[:8]:>8}", end="")
    print()
    for n1 in names:
        print(f"  {n1[:14]:>14}", end="")
        for n2 in names:
            corr = np.corrcoef(detrended[n1], detrended[n2])[0, 1]
            print(f" {corr:>8.3f}", end="")
        print()

    print(f"\n  Interpretation:")
    # Average correlation between non-adjacent regions
    top_bottom_corr = np.corrcoef(detrended[names[0]], detrended[names[-1]])[0, 1]
    top_mid_corr = np.corrcoef(detrended[names[0]], detrended[names[2]])[0, 1]
    print(f"  Top vs Bottom correlation: {top_bottom_corr:.3f}")
    print(f"  Top vs Middle correlation: {top_mid_corr:.3f}")
    if top_bottom_corr > 0.7 and top_mid_corr > 0.7:
        print(f"  → HIGH sync across frame = FRAME-RATE BEATING (global)")
        print(f"    All regions pulse together → per-frame correction needed")
    elif top_bottom_corr < 0.3:
        print(f"  → LOW sync = ROLLING SHUTTER BANDING")
        print(f"    Different rows pulse at different phases → per-row correction needed")
    else:
        print(f"  → MIXED: likely both rolling shutter AND frame-rate beating")

    # ============================================================
    # TEST 3: Row profile visualization
    # ============================================================
    print(f"\n{'='*60}")
    print(f"TEST 3: ROW PROFILE VISUALIZATION")
    print(f"{'='*60}")

    # Create image showing row profiles for frames 0-5
    pw, ph = 1920, 1200
    img = np.zeros((ph, pw, 3), dtype=np.uint8)

    colors = [(0,0,255), (0,255,0), (255,255,0), (255,0,255), (0,255,255), (255,128,0)]

    # Top half: raw row profiles
    # Bottom half: detrended row profiles (banding only)
    for panel, data, title in [
        (0, row_profiles, "RAW row brightness profile"),
        (1, banding_profiles, "DETRENDED (banding only, trend removed)"),
    ]:
        y_off = panel * ph // 2
        region_h = ph // 2

        show_frames = min(6, n)
        all_v = data[:show_frames].flatten()
        vmin, vmax = all_v.min() - 1, all_v.max() + 1
        if vmax - vmin < 2:
            vmin -= 1; vmax += 1

        def v2y(v):
            return int(y_off + region_h - 1 - (v - vmin) / (vmax - vmin) * (region_h - 60) - 30)

        # Grid
        for gy in range(y_off + 30, y_off + region_h - 30, (region_h - 60) // 6):
            img[gy, 50:pw-50] = [30, 30, 30]

        for fi in range(show_frames):
            prof = data[fi]
            color = colors[fi % len(colors)]
            for r in range(1, h):
                x0 = int((r-1) / h * (pw - 120)) + 60
                x1 = int(r / h * (pw - 120)) + 60
                cv2.line(img, (x0, v2y(prof[r-1])), (x1, v2y(prof[r])), color, 1)

        cv2.putText(img, title, (60, y_off + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        for fi in range(show_frames):
            cv2.putText(img, f'F{fi}', (60 + fi*80, y_off + region_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[fi % len(colors)], 1)
        cv2.putText(img, 'Row 0 (top)', (60, y_off + region_h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180,180,180), 1)
        cv2.putText(img, f'Row {h} (bottom)', (pw - 200, y_off + region_h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180,180,180), 1)

    cv2.imwrite('tmp/diagnose_row_profiles.png', img)
    print(f"Saved tmp/diagnose_row_profiles.png")

    # ============================================================
    # TEST 4: Temporal trace visualization
    # ============================================================
    img2 = np.zeros((600, 1920, 3), dtype=np.uint8)

    all_traces = np.concatenate([t for t in region_traces.values()])
    vmin, vmax = all_traces.min() - 2, all_traces.max() + 2

    def v2y(v):
        return int(600 - 1 - (v - vmin) / (vmax - vmin) * 540 - 30)

    for gy in range(30, 570, 60):
        img2[gy, 50:1870] = [30, 30, 30]

    for ci, (name, trace) in enumerate(region_traces.items()):
        color = colors[ci % len(colors)]
        for i in range(1, len(trace)):
            x0 = int((i-1) / len(trace) * 1800) + 60
            x1 = int(i / len(trace) * 1800) + 60
            cv2.line(img2, (x0, v2y(trace[i-1])), (x1, v2y(trace[i])), color, 2)
        cv2.putText(img2, name, (60 + ci*300, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.putText(img2, 'Temporal traces at different vertical positions',
                (60, 580), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    cv2.imwrite('tmp/diagnose_temporal_traces.png', img2)
    print(f"Saved tmp/diagnose_temporal_traces.png")

    # ============================================================
    # SUMMARY
    # ============================================================
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")

    avg_banding = banding_amp.mean()
    frame_mean = np.array([f.mean() for f in frames])
    frame_std = frame_mean.std()
    frame_range = frame_mean.max() - frame_mean.min()

    print(f"\n  Spatial banding amplitude (within frame): {avg_banding:.2f}")
    print(f"  Temporal frame-mean variation (between frames): std={frame_std:.2f}, range={frame_range:.1f}")
    print(f"  Ratio (temporal/spatial): {frame_std/avg_banding:.1f}x")

    if frame_std / avg_banding > 2:
        print(f"\n  → TEMPORAL BEATING DOMINATES ({frame_std/avg_banding:.1f}x stronger)")
        print(f"    The flicker is primarily frame-to-frame brightness changes.")
        print(f"    Per-FRAME correction is the right approach, not per-row.")
    elif avg_banding / frame_std > 2:
        print(f"\n  → SPATIAL BANDING DOMINATES ({avg_banding/frame_std:.1f}x stronger)")
        print(f"    The flicker is primarily horizontal bands within frames.")
        print(f"    Per-ROW correction is the right approach.")
    else:
        print(f"\n  → BOTH effects present (similar magnitude)")
        print(f"    Need both per-frame AND per-row correction.")


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else \
        "/mnt/d/Videos/Port Macquarie Latin Festival 2026/C1608.MP4"
    diagnose(path)
