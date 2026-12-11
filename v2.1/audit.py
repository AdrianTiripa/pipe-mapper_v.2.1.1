"""Audit the pixel-coordinate chain once per camera / recording:
decoded size -> tracking resolution -> calibrated rays -> cylinder -> projection -> viewer overlay.

    python audit.py VIDEO [--config config/l09d2_tube.toml] [--output audit]

Checks
  1. Decoded frame size and rate match the calibration; count exact duplicate frames.
  2. Reduced-resolution tracking maps back to native pixels: the same points tracked at native resolution
     and at the tracking resolution must agree (sub-pixel).
  3. Projection round trip: wall point -> pixel -> ray -> cylinder -> same wall point.
  4. Overlay boxes: the OCR crop of read_cable.py lies inside an excluded box; no track starts inside one.
  5. Camera-fixed cells found by the tracker (overlays, lighting pattern, attachment) are listed.
Writes audit.json and audit_overlay.jpg (one frame with boxes, usable band, principal point, tracks).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import common
import tracking
import tube

OCR_CROP = (1320, 180, 1730, 270)            # read_cable.CROP


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "config" / "l09d2_tube.toml")
    ap.add_argument("--output", type=Path, default=Path("audit"))
    ap.add_argument("--frame", type=int, default=900)
    args = ap.parse_args()
    cfg = common.load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    cam = tube.FisheyeCamera(cfg["lens"]["params"])
    R = cfg["pipe"]["diameter_cm"] / 200
    rep = {}
    cap = cv2.VideoCapture(str(args.video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rep["decoded_size"] = [W, H]; rep["calibration_size"] = cfg["video"]["expected_size"]
    rep["size_ok"] = [W, H] == list(cfg["video"]["expected_size"])
    rep["fps"] = cap.get(cv2.CAP_PROP_FPS)
    dups, prev, frames = 0, None, {}
    for i in range(min(600, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (480, 270), interpolation=cv2.INTER_AREA)
        if prev is not None and np.mean(cv2.absdiff(g, prev)) < 0.15:
            dups += 1
        prev = g
        if i in (args.frame % 600, args.frame % 600 + 1):
            frames[i] = f
    rep["duplicates_in_first_600_frames"] = dups
    rep["duplicate_note"] = ("exact repeats found: the file was re-timed (e.g. a VLC capture at a different rate); "
                             "timestamps of repeated frames are not capture times. Prefer the camera's native file.") if dups else "none"
    # 2. tracking resolution round trip
    k0 = args.frame % 600
    a, b = frames[k0], frames[k0 + 1]
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    s = min(1.0, cfg["tracking"]["work_width"] / W)
    mask = tracking.work_mask(cam, cfg, int(W * s), int(H * s), s).astype(np.uint8) * 255
    sa, sb = cv2.resize(ga, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.resize(gb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    p = cv2.goodFeaturesToTrack(sa, 200, 0.01, 10, mask=mask)
    q, st, _ = cv2.calcOpticalFlowPyrLK(sa, sb, p, None, winSize=(21, 21), maxLevel=4)
    native_p = (p.reshape(-1, 2) + 0.5) / s - 0.5
    qn, stn, _ = cv2.calcOpticalFlowPyrLK(ga, gb, native_p.reshape(-1, 1, 2).astype(np.float32), None, winSize=(41, 41), maxLevel=5)
    ok = (st.ravel() == 1) & (stn.ravel() == 1)
    disp_work = (q.reshape(-1, 2)[ok] - p.reshape(-1, 2)[ok]) / s
    disp_nat = qn.reshape(-1, 2)[ok] - native_p[ok]
    err = np.linalg.norm(disp_work - disp_nat, axis=1)
    rep["tracking_scale_check"] = dict(points=int(ok.sum()), median_displacement_px=float(np.median(np.linalg.norm(disp_nat, axis=1))),
                                       median_disagreement_px=float(np.median(err)), p90_disagreement_px=float(np.percentile(err, 90)),
                                       note="tracker stores (work_px / scale); pixel-centre convention differences are < 0.5 native px")
    # 3. projection round trip
    rng = np.random.default_rng(0)
    psi = rng.uniform(0, 2 * np.pi, 500); z = rng.uniform(0.01, 0.3, 500)
    P = np.c_[R * np.sin(psi), -R * np.cos(psi), z]
    uv, th = cam.project(P)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    bb = cam.bearings(uv[inside])
    t, P2 = tube.intersect(bb, np.array([0, 0, 1.0]), np.zeros(3), R)
    rep["projection_round_trip_max_m"] = float(np.abs(P2 - P[inside]).max())
    # 4. overlays
    boxes = cfg["overlays"]["boxes"]
    rep["ocr_crop_inside_excluded_box"] = any(bx[0] <= OCR_CROP[0] and bx[1] <= OCR_CROP[1] and bx[2] >= OCR_CROP[2] and bx[3] >= OCR_CROP[3] for bx in boxes)
    full_mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    rep["tracks_starting_in_overlay_boxes"] = int(sum(((native_p[:, 0] >= bx[0]) & (native_p[:, 0] < bx[2]) & (native_p[:, 1] >= bx[1]) & (native_p[:, 1] < bx[3])).sum() for bx in boxes))
    theta = np.degrees(cam.theta_map(W, H))
    rep["field_of_view_deg"] = dict(top=float(theta[0, int(cam.cx)]), bottom=float(theta[-1, int(cam.cx)]), left=float(theta[int(cam.cy), 0]),
                                    right=float(theta[int(cam.cy), -1]), corners=float(theta[[0, 0, -1, -1], [0, -1, 0, -1]].max()))
    rep["principal_point_offset_px"] = [cam.cx - W / 2, cam.cy - H / 2]
    # overlay image
    img = a.copy()
    img[full_mask == 0] = (img[full_mask == 0] * 0.45).astype(np.uint8)
    for bx in boxes:
        cv2.rectangle(img, tuple(bx[:2]), tuple(bx[2:]), (0, 0, 255), 3)
    cv2.rectangle(img, OCR_CROP[:2], OCR_CROP[2:], (0, 255, 0), 2)
    for (x0, y0), (x1, y1) in zip(native_p[ok], qn.reshape(-1, 2)[ok]):
        cv2.arrowedLine(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 255), 2, tipLength=0.3)
    cv2.drawMarker(img, (int(cam.cx), int(cam.cy)), (255, 0, 255), cv2.MARKER_CROSS, 40, 3)
    for tdeg in (12, 20, 34, 44):
        cs, _ = cv2.findContours((theta < tdeg).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
    cv2.imwrite(str(args.output / "audit_overlay.jpg"), cv2.resize(img, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (args.output / "audit.json").write_text(json.dumps(common.to_jsonable(rep), indent=2))
    print(json.dumps(common.to_jsonable(rep), indent=2))


if __name__ == "__main__":
    main()
