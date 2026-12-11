"""Stage 2 of v1.5: the "unrolled pipe" - the wall as a flat image, station along x, clock position along y.

For every frame, the tube model says where each wall point (station s, clock angle psi) appears in the
image: a point on the cylinder of radius R, at distance z ahead of the camera along the axis, at clock psi,
using the camera's pose in the tube estimated for that frame (tilt + offset). Only the band
theta_band_deg (off-axis angle) is sampled; samples near theta_best_deg get the most weight
(sharp, well lit, not too oblique). Each frame paints the rows of the strip it covers; overlapping frames
are averaged with those weights.

Rows (y) run 12 -> 3 -> 6 -> 9 -> 12 o'clock, clockwise looking downstream (direction of increasing station).
"""
import time

import cv2
import numpy as np

import tube


def run(video, cfg, odo, station, log=print):
    cam = tube.FisheyeCamera(cfg["lens"]["params"])
    R = cfg["pipe"]["diameter_cm"] / 200.0
    u_cfg = cfg["unroll"]
    ds = min(u_cfg["station_step_m"], R/20) if u_cfg["adaptive_band"] else u_cfg["station_step_m"]
    n_clock = int(u_cfg["clock_bins"])
    th_lo, th_hi = np.radians(u_cfg["theta_band_deg"])
    th_best, th_sigma = np.radians(u_cfg["theta_best_deg"]), np.radians(u_cfg["theta_sigma_deg"])
    z_near, z_far = R / np.tan(th_hi), R / np.tan(th_lo)            # band of wall ahead of the camera (centred camera)
    if u_cfg["adaptive_band"]:
        z_near, z_far = 0.0, 8.0 * R
    s_min, s_max = float(np.nanmin(station)) - 0.05, float(np.nanmax(station)) + z_far + 0.05
    n_rows = int(np.ceil((s_max - s_min) / ds)) + 1
    acc = np.zeros((n_rows, n_clock, 3), np.float32)
    wsum = np.zeros((n_rows, n_clock), np.float32)
    psi = np.radians((np.arange(n_clock) + .5) * 360.0 / n_clock)
    pos = {int(f): k for k, f in enumerate(odo["frames"])}

    cap = cv2.VideoCapture(str(video))
    index, t0 = -1, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        k = pos.get(index)
        if k is None or odo["status"][k] != 0 or not np.isfinite(station[k]):
            continue
        tx, ty, ox, oy = odo["pose"][k]
        a = np.array([tx, ty, 1.0]); a /= np.linalg.norm(a)
        o = np.array([ox, oy, 0.0])
        up, right = tube.cross_section_axes(a)
        s_cam = -o @ a                                               # camera's own position along the axis
        r0 = int(np.floor((station[k] + z_near - s_min) / ds))
        r1 = int(np.ceil((station[k] + z_far - s_min) / ds))
        rows = np.arange(max(r0, 0), min(r1, n_rows - 1) + 1)
        if not len(rows):
            continue
        z = s_min + rows * ds - station[k]                           # distance ahead of the camera
        # wall points: axis point at axial position (s_cam + z) plus R in the clock direction
        P = (o[None, None, :] + (s_cam + z)[:, None, None] * a[None, None, :]
             + R * (np.cos(psi)[None, :, None] * up + np.sin(psi)[None, :, None] * right))
        uv, theta = cam.project(P.reshape(-1, 3))
        uv = uv.reshape(len(rows), n_clock, 2).astype(np.float32)
        theta = theta.reshape(len(rows), n_clock)
        if u_cfg["adaptive_band"]:
            # Fraction of the calibrated field of view in the direction of this pixel.
            # The rectangular sensor can see very different angles above and beside its principal point.
            dx, dy = uv[...,0] - cam.cx, uv[...,1] - cam.cy
            edge_frac = np.maximum(np.where(dx >= 0, dx/(frame.shape[1]-1-cam.cx), -dx/cam.cx),
                                   np.where(dy >= 0, dy/(frame.shape[0]-1-cam.cy), -dy/cam.cy))
            w = np.exp(-((edge_frac-.72)/.23)**2) * (edge_frac >= .20) * (edge_frac < .98) * (theta < np.pi/2)
        else:
            w = np.exp(-((theta - th_best) / th_sigma) ** 2) * ((theta >= th_lo) & (theta <= th_hi))
        inside = (uv[..., 0] >= 1) & (uv[..., 0] < frame.shape[1] - 1) & (uv[..., 1] >= 1) & (uv[..., 1] < frame.shape[0] - 1)
        for left, top, right, bottom in cfg["odometry"]["overlay_boxes"]:
            inside &= ~((uv[..., 0] >= left) & (uv[..., 0] < right) &
                        (uv[..., 1] >= top) & (uv[..., 1] < bottom))
        w = (w * inside).astype(np.float32)
        if not w.any():
            continue
        colour = cv2.remap(frame, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR).astype(np.float32)
        acc[rows] += colour * w[..., None]
        wsum[rows] += w
        if index % 1000 == 0:
            log(f"  unrolled up to frame {index} ({time.time() - t0:.0f} s)")
    cap.release()
    strip = np.where(wsum[..., None] > 1e-6, acc / np.maximum(wsum[..., None], 1e-6), np.nan)
    log(f"  unrolled wall: {n_rows} rows x {n_clock} clock bins, {np.mean(wsum > 0) * 100:.0f} % covered, "
        f"{time.time() - t0:.0f} s")
    return dict(strip=strip, weight=wsum, s_min=s_min, ds=ds, n_clock=n_clock)


def to_image(unrolled, height_px=None):
    """BGR image: station left -> right, clock 12 (top) -> 3 -> 6 (middle) -> 9 -> 12 (bottom). Unseen = dark grey."""
    s = unrolled["strip"]
    img = np.where(np.isfinite(s), s, 40).clip(0, 255).astype(np.uint8)       # rows = station, cols = clock
    img = np.transpose(img, (1, 0, 2))                                        # rows = clock, cols = station
    if height_px:
        img = cv2.resize(img, (img.shape[1], int(height_px)), interpolation=cv2.INTER_AREA)
    return img
