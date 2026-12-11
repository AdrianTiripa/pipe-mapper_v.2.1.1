"""Stage 1: multi-frame point tracks.

Pyramidal Lucas-Kanade on a reduced-resolution grey image, with a forward-backward check. A track keeps one
id for as long as it survives, so later stages can measure motion between frames several steps apart
(keyframes) instead of only between neighbours: slow motion accumulates baseline, fast motion keeps every
intermediate frame for overlap.

Exact duplicate frames (the VLC re-record repeats about every sixth frame) are detected and skipped: they
carry no new information and their timestamps are not capture times.

Camera-fixed artefacts (overlay text, parts of the centring attachment, lens dirt) are found as tracks that
stay still while the rest of the image moves; their cells are masked from detection and reported.

Coordinates are stored in NATIVE pixels (the lens calibration's frame). Verified by the round-trip test in
audit.py.
"""
import time

import cv2
import numpy as np

import tube
from common import overlay_mask

VERSION = 4


def work_mask(cam, cfg, width, height, scale):
    small = tube.FisheyeCamera([cam.fx * scale, cam.fy * scale, cam.cx * scale, cam.cy * scale, *cam.k])
    theta = np.degrees(small.theta_map(width, height))
    lo, hi = cfg["tracking"]["theta_range_deg"]
    return (theta >= lo) & (theta <= hi) & overlay_mask(height, width, cfg["overlays"]["boxes"], scale)


def track_video(video, cfg, log=print):
    t_cfg = cfg["tracking"]
    cam = tube.FisheyeCamera(cfg["lens"]["params"])
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if [W, H] != list(cfg["video"]["expected_size"]):
        raise ValueError(f"Calibration expects {cfg['video']['expected_size']}, video is {W}x{H}.")
    scale = min(1.0, t_cfg["work_width"] / W)          # never upsample a smaller recording
    w, h = int(round(W * scale)), int(round(H * scale))
    base = work_mask(cam, cfg, w, h, scale)
    base_u8 = base.astype(np.uint8) * 255
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lk = dict(winSize=(21, 21), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    gx, gy = t_cfg["grid"]
    per_cell = max(4, int(t_cfg["max_tracks"] / (gx * gy)))
    static_hits = np.zeros((h // 16 + 1, w // 16 + 1), np.float32)

    frames, times, dup, sharp, bright = [], [], [], [], []
    table = {}                                   # frame index -> (ids int32, xy float32 native px)
    prev_small = prev_gray = None
    pts = np.zeros((0, 2), np.float32); ids = np.zeros(0, np.int32); vel = np.zeros((0, 2), np.float32)
    still = np.zeros(0, np.float32)
    next_id, index, t0 = 0, -1, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        frames.append(index)
        ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0        # container timestamp (dropped capture frames leave gaps)
        times.append(ts if ts > 0 or index == 0 else index / fps)
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (w, h), interpolation=cv2.INTER_AREA)
        is_dup = prev_small is not None and float(np.mean(cv2.absdiff(small, prev_small))) < t_cfg["duplicate_mad"]
        dup.append(is_dup)
        sharp.append(float(cv2.Laplacian(small, cv2.CV_32F)[base].var()))
        bright.append(float(small[base].mean()))
        prev_small = small
        if is_dup:
            continue
        gray = clahe.apply(small)
        if prev_gray is not None and len(pts):
            guess = (pts + vel).astype(np.float32)
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts.reshape(-1, 1, 2), guess.reshape(-1, 1, 2),
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, nxt, None, **lk)
            nxt = nxt.reshape(-1, 2); back = back.reshape(-1, 2)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - pts, axis=1) < t_cfg["fb_max_px"])
            xi = np.clip(np.rint(nxt[:, 0]).astype(int), 0, w - 1); yi = np.clip(np.rint(nxt[:, 1]).astype(int), 0, h - 1)
            good &= (nxt[:, 0] >= 0) & (nxt[:, 0] < w) & (nxt[:, 1] >= 0) & (nxt[:, 1] < h) & base[yi, xi]
            flow = np.linalg.norm(nxt - pts, axis=1)
            med = float(np.median(flow[good])) if good.any() else 0.0
            # camera-fixed artefact: a track that keeps still while the image moves
            still = np.where(flow < 0.3, still + 1, 0) if med * (1 / scale) > t_cfg["static_motion_px"] else still
            fixed = good & (still >= 8)
            if fixed.any():
                np.add.at(static_hits, ((pts[fixed, 1] // 16).astype(int), (pts[fixed, 0] // 16).astype(int)), 1)
            good &= ~fixed
            vel = (nxt - pts)[good]; pts = nxt[good]; ids = ids[good]; still = still[good]
        # replenish, balanced over a grid, away from existing tracks and static cells
        if len(pts) < 0.85 * t_cfg["max_tracks"]:
            m = base_u8.copy()
            static = cv2.resize((static_hits >= 5).astype(np.uint8), (static_hits.shape[1] * 16, static_hits.shape[0] * 16),
                                interpolation=cv2.INTER_NEAREST)[:h, :w]
            m[static > 0] = 0
            for x, y in pts:
                cv2.circle(m, (int(x), int(y)), int(t_cfg["min_distance_px"]), 0, -1)
            counts = np.zeros((gy, gx), int)
            if len(pts):
                np.add.at(counts, (np.minimum(gy - 1, (pts[:, 1] * gy / h).astype(int)),
                                   np.minimum(gx - 1, (pts[:, 0] * gx / w).astype(int))), 1)
            new = []
            for cy in range(gy):
                for cx in range(gx):
                    need = per_cell - counts[cy, cx]
                    if need <= 2:
                        continue
                    y0, y1, x0, x1 = cy * h // gy, (cy + 1) * h // gy, cx * w // gx, (cx + 1) * w // gx
                    sub = m[y0:y1, x0:x1]
                    if not sub.any():
                        continue
                    c = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], need, t_cfg["quality"], t_cfg["min_distance_px"], mask=sub)
                    if c is not None:
                        new.append(c.reshape(-1, 2) + [x0, y0])
            if new:
                new = np.vstack(new).astype(np.float32)
                pts = np.vstack([pts, new]); vel = np.vstack([vel, np.zeros_like(new)])
                ids = np.r_[ids, np.arange(next_id, next_id + len(new), dtype=np.int32)]
                still = np.r_[still, np.zeros(len(new), np.float32)]
                next_id += len(new)
        table[index] = (ids.copy(), (pts / scale).astype(np.float32))
        prev_gray = gray
        if index % 1000 == 0 and index:
            log(f"  tracked {index} frames ({time.time() - t0:.0f} s), {len(pts)} live tracks")
    cap.release()
    n_static = int((static_hits >= 5).sum())
    log(f"  {len(frames)} frames, {int(np.sum(dup))} exact duplicates skipped, {next_id} track ids, "
        f"{n_static} camera-fixed 16-px cells masked, {time.time() - t0:.0f} s")
    return dict(frames=np.array(frames), times=np.array(times), fps=fps, duplicate=np.array(dup), table=table,
                sharpness=np.array(sharp), brightness=np.array(bright), static_cells=n_static,
                static_map=(static_hits >= 5), work_scale=scale)
