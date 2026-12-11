"""Stage 4: find places the camera saw on insertion AND on withdrawal, from images alone.

Station is used only to split the passes (before / after the farthest point), never to accept a match:
otherwise the trajectory would merely confirm its own assumptions.

1. Keyframes every revisit.step_s on each pass; SIFT on a half-resolution grey image inside the usable mask.
2. Appearance score for every insertion x withdrawal pair: mutual ratio-test matches.
3. Reverse temporal order: withdrawal revisits insertion in reverse, so the associations must form a
   monotone path (insertion time up <=> withdrawal time down). The path is found by dynamic programming on
   the score matrix, allowing skips (stretches with no revisit, e.g. a different camera roll).
4. Geometric verification of each path pair: essential matrix on calibrated rays (RANSAC), inliers spread
   over >= 3 clock quadrants, and a margin over the best pair OFF the path for the same insertion frame
   (repeated seams and similar cardboard are the hard negatives).
5. For verified pairs the axial offset between the two camera positions is measured with the cylinder
   model on the verified inliers (same estimator as the odometry, one interval): s_withdrawal - s_insertion.
Accepted and rejected associations are both exported with their reasons.
"""
import time

import cv2
import numpy as np

import motion as motion_mod
import tube
from common import overlay_mask

VERSION = 2


def features(video, frames, cfg, scale=0.5):
    cam = tube.FisheyeCamera(cfg["lens"]["params"])
    W, H = cfg["video"]["expected_size"]
    w, h = int(W * scale), int(H * scale)
    small = tube.FisheyeCamera([cam.fx * scale, cam.fy * scale, cam.cx * scale, cam.cy * scale, *cam.k])
    th = np.degrees(small.theta_map(w, h))
    mask = ((th > 8) & (th < 50) & overlay_mask(h, w, cfg["overlays"]["boxes"], scale)).astype(np.uint8) * 255
    sift = cv2.SIFT_create(nfeatures=int(cfg["revisit"]["features"]), contrastThreshold=0.01)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = {}
    cap = cv2.VideoCapture(str(video))
    wanted = sorted(set(frames))
    for f in wanted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        g = clahe.apply(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (w, h), interpolation=cv2.INTER_AREA))
        kp, des = sift.detectAndCompute(g, mask)
        if des is None:
            continue
        out[f] = (np.array([k.pt for k in kp], np.float32) / scale, des)
    cap.release()
    return out


def mutual_matches(a, b, bf, ratio=0.8):
    if a[1] is None or b[1] is None or len(a[1]) < 2 or len(b[1]) < 2:
        return np.zeros((0, 2), int)
    fwd = bf.knnMatch(a[1], b[1], k=2)
    back = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(b[1], a[1], k=2)
            if len(m) == 2 and m[0].distance < ratio * m[1].distance}
    pairs = [(m[0].queryIdx, m[0].trainIdx) for m in fwd
             if len(m) == 2 and m[0].distance < ratio * m[1].distance and back.get(m[0].trainIdx) == m[0].queryIdx]
    return np.array(pairs, int).reshape(-1, 2)


def monotone_path(S, skip_cost=0.0):
    """Max-score path through S (rows: insertion ascending, cols: withdrawal DESCENDING in time) that is
    non-decreasing in both indices, allowing rows/cols to be skipped. Returns list of (i, j)."""
    n, m = S.shape
    D = np.zeros((n + 1, m + 1)); B = np.zeros((n + 1, m + 1), int)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opts = (D[i - 1, j - 1] + S[i - 1, j - 1], D[i - 1, j] - skip_cost, D[i, j - 1] - skip_cost)
            B[i, j] = int(np.argmax(opts)); D[i, j] = opts[B[i, j]]
    i, j, path = n, m, []
    while i > 0 and j > 0:
        if B[i, j] == 0:
            path.append((i - 1, j - 1)); i -= 1; j -= 1
        elif B[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return path[::-1]


def verify(fa, fb, pairs, cam, cfg):
    """Essential-matrix inliers between two frames; returns (inlier mask, quadrants with >= 5 inliers)."""
    if len(pairs) < 12:
        return np.zeros(len(pairs), bool), 0, np.eye(3)
    ua, ub = fa[0][pairs[:, 0]].astype(float), fb[0][pairs[:, 1]].astype(float)
    ba, bb = cam.bearings(ua), cam.bearings(ub)
    pa, pb = ba[:, :2] / ba[:, 2:], bb[:, :2] / bb[:, 2:]
    E, inl = cv2.findEssentialMat(pa, pb, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.5 / cam.f)
    if E is None or inl is None or E.shape != (3, 3):
        return np.zeros(len(pairs), bool), 0, np.eye(3)
    inl = inl.ravel().astype(bool)
    _, Rm, _, _ = cv2.recoverPose(E, pa[inl], pb[inl], np.eye(3))
    q = motion_mod.quadrant_counts(ua[inl], cam)
    return inl, int((q >= 5).sum()), Rm


def run(video, motion, station, cfg, log=print, precomputed=None):
    r_cfg = cfg["revisit"]
    cam = tube.FisheyeCamera(cfg["lens"]["params"])
    radius = cfg["pipe"]["diameter_cm"] / 200.0
    fps = motion["fps"]
    n = len(station)
    t0 = time.time()
    # passes: before the first / after the last time the station is within 3 cm of its maximum
    near = np.flatnonzero(station >= station.max() - 0.03)
    turn_a, turn_b = int(near[0]), int(near[-1])
    step = max(1, int(round(r_cfg["step_s"] * fps)))
    dup = motion["duplicate"]
    ins = [f for f in range(0, turn_a, step) if not dup[f]]
    wd = [f for f in range(turn_b, n, step) if not dup[f]][::-1]       # descending time
    if precomputed and precomputed["insertion_frames"] == ins and precomputed["withdrawal_frames_all"] == wd:
        feats, S, M = precomputed["feats"], precomputed["score"], precomputed["matches"]
        ins = [f for f in ins if f in feats]; wd = [f for f in wd if f in feats]
        log("  appearance scores reused")
    else:
        wd_all = list(wd)
        feats = features(video, ins + wd, cfg)
        ins = [f for f in ins if f in feats]; wd = [f for f in wd if f in feats]
        bf = cv2.BFMatcher(cv2.NORM_L2)
        S = np.zeros((len(ins), len(wd)))
        M = {}
        for i, fa in enumerate(ins):
            for j, fb in enumerate(wd):
                p = mutual_matches(feats[fa], feats[fb], bf)
                S[i, j] = len(p); M[i, j] = p
        precomputed = dict(insertion_frames=ins, withdrawal_frames_all=wd_all, feats=feats, score=S, matches=M)
        log(f"  appearance scores: {len(ins)} x {len(wd)} keyframes ({time.time() - t0:.0f} s)")
    # score above a per-row background (repeated texture gives every pair some matches)
    bg = np.median(S, axis=1, keepdims=True)
    path = monotone_path(np.maximum(S - bg - 10, 0) ** 0.5)
    rows = []
    for i, j in path:
        fa, fb = ins[i], wd[j]
        p = M[i, j]
        inl, quads, Rm = verify(feats[fa], feats[fb], p, cam, cfg)
        off = np.delete(S[i], [max(0, j - 2), j - 1, j, min(len(wd) - 1, j + 1), min(len(wd) - 1, j + 2)])
        alt = float(off.max()) if len(off) else 0.0
        rec = dict(frame_insertion=fa, frame_withdrawal=fb, t_insertion=fa / fps, t_withdrawal=fb / fps,
                   matches=int(len(p)), inliers=int(inl.sum()), quadrants=quads, best_off_path=alt)
        reason = None
        if inl.sum() < r_cfg["min_inliers"]:
            reason = f"{int(inl.sum())} geometric inliers < {r_cfg['min_inliers']}"
        elif quads < cfg["motion"]["min_quadrants"]:
            reason = f"inliers cover {quads} clock quadrants"
        elif len(p) < r_cfg["ratio_margin"] * alt:
            reason = f"not distinctive: {len(p)} matches vs {alt:.0f} for another withdrawal frame"
        if reason is None:
            ua, ub = feats[fa][0][p[inl, 0]].astype(float), feats[fb][0][p[inl, 1]].astype(float)
            b0, b1 = cam.bearings(ua), cam.bearings(ub)
            b1r = b1 @ Rm                                   # de-rotated: camera roll/tilt change between passes removed
            axis = motion_mod.foe_axis([(b0, b1r)])[0]
            prior = np.array([axis[0] / axis[2], axis[1] / axis[2], 0, 0])
            rvec = cv2.Rodrigues(Rm)[0].ravel()
            item = dict(uv0=ua, b0=b0, b1=b1, rot0=rvec,
                        centred=float(np.median(motion_mod.centred_dz(b0, b1r, radius, axis)[0])))
            pose, res = motion_mod.solve_window([item], cam, radius, cfg["motion"], prior, np.random.default_rng(0))
            r = res[0]
            disp = float(np.median(np.linalg.norm(ub - ua, axis=1)))
            if r["resid_px"] > cfg["motion"]["gate_px"] + cfg["motion"]["gate_rel"] * disp:
                reason = f"cylinder fit residual {r['resid_px']:.1f} px"
            else:
                sd = float(np.hypot(r["sd_fit"], 0.04 * abs(r["dz"]) + 1e-3))
                # dz: withdrawal minus insertion position. The fusion row is s_ins - s_wd = -dz.
                rec.update(dz=-r["dz"], sd=sd, centred=-item["centred"], resid_px=r["resid_px"],
                           roll_deg=float(np.degrees(np.linalg.norm(rvec))))
        rec["accepted"] = reason is None
        rec["reason"] = reason
        rows.append(rec)
    acc = [r for r in rows if r["accepted"]]
    log(f"  revisit path {len(rows)} pairs, {len(acc)} verified ({time.time() - t0:.0f} s)")
    return dict(pairs=rows, insertion_frames=ins, withdrawal_frames=wd, score=S, turn=(turn_a, turn_b),
                precomputed=precomputed)
