"""Stage 5: inspection findings as REGIONS observed over many frames.

v2.0.1 turned each unusual point track into a candidate and grouped candidates in 3-D on a broken trajectory:
the hole near 0:58 had novelty z = 20-23 but was split over 12 groups spread across 9 cm, each scored by a
representative chosen for view count (group 513: max z 21.4, score 1.3); the best ranked 86th of 790 and
received no reconstruction. Here:

1. Appearance evidence per sampled frame: patch novelty (v2.0.1's patch_scores, unchanged: comparison with
   spatially separated tiles at the same viewing angle, two scales). Cells with z >= novelty_z form blobs.
2. Blobs are linked from frame to frame by the multi-frame point tracks (median displacement of the tracks
   inside a blob predicts where it goes), so one physical region keeps one identity while it moves through
   the image. Appearance evidence, persistence and geometric departure are kept as separate signals.
3. Location, per observation: the ray to the blob's OUTERMOST pixel (largest angle from the tube axis: the
   end closest to the wall, i.e. the attachment of a protruding object) is intersected with the cylinder at
   the camera's station and pose -> wall-attachment station. The camera station is NOT the object's station:
   a forward camera sees objects ahead of it.
4. Radial position, when supported: for a point at radius r the wall projection overshoots by R/r, and the
   overshoot shrinks as the camera approaches: a_i = (s_obj - s_cam_i) R/r. A line fit of the projected
   ahead distance a_i against camera station gives R/r (slope) and s_obj. r/R = 1 for wall marks; r/R < 1 for
   objects inside the bore. Reported only with enough camera baseline and a good fit.
5. Regions of one pass that overlap in station and clock are merged (a torn hole is one finding); insertion
   and withdrawal regions at the same station and clock are linked as one finding seen twice.
6. Ranking by evidence and by the availability of useful views. Nothing about screws, colours, spacing or
   clock preference is encoded.
"""
import base64
import time

import cv2
import numpy as np

import motion as motion_mod
import tube
from common import overlay_mask

VERSION = 8


def patch_scores(image, mask, angle, cell):
    """From Pipe Mapper v2.0.1 source_events.patch_scores (unchanged)."""
    from scipy.spatial import cKDTree
    h, w = image.shape[:2]
    rows, cols = h // cell, w // cell
    if min(rows, cols) < 1:
        return np.empty((0, 0))
    h, w = rows * cell, cols * cell
    small = cv2.resize(image[:h, :w], (cols * 4, rows * 4), interpolation=cv2.INTER_AREA)
    desc = small.reshape(rows, 4, cols, 4, 3).transpose(0, 2, 1, 3, 4).reshape(rows, cols, 48).astype(float)
    angle_band = np.floor(angle[cell // 2:h:cell, cell // 2:w:cell] / 10)
    valid = mask[:h, :w].reshape(rows, cell, cols, cell).all(axis=(1, 3))
    scores = np.full((rows, cols), np.nan)
    for band in np.unique(angle_band[valid]):
        yy, xx = np.where(valid & (angle_band == band))
        if len(yy) < 16:
            continue
        vectors = desc[yy, xx]
        distances, idx = cKDTree(vectors).query(vectors, k=16)
        separated = np.maximum(np.abs(xx[:, None] - xx[idx]), np.abs(yy[:, None] - yy[idx])) > 1
        nearest = np.sort(np.where(separated, distances, np.inf), axis=1)[:, :3]
        deviation = np.median(nearest, axis=1) / np.sqrt(desc.shape[-1])
        reference = np.median(deviation)
        spread = max(1.0, 1.4826 * np.median(np.abs(deviation - reference)))
        scores[yy, xx] = (deviation - reference) / spread
    return scores


def circular_mean_deg(a):
    return float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(a))))) % 360)


def frame_pose(motion, n_frames):
    """Per-frame (axis in camera coords, offset vector) from the keyframe intervals (accepted pose, else FOE)."""
    axes = np.tile([0.0, 0.0, 1.0], (n_frames, 1)); offs = np.zeros((n_frames, 2))
    for it in motion["intervals"]:
        a = it["foe_axis"]; o = np.zeros(2)
        if np.isfinite(it["pose"]).all():
            p = it["pose"]; a = np.array([p[0], p[1], 1.0]); a /= np.linalg.norm(a); o = p[2:4]
        axes[it["k0"]:it["k1"] + 1] = a; offs[it["k0"]:it["k1"] + 1] = o
    return axes, offs


def ray_station(cam, uv, axis, off, radius):
    """Wall intersection of the ray through native pixel uv: (axial distance ahead, clock deg, angle from axis)."""
    b = cam.bearings(np.asarray(uv, float).reshape(1, 2))
    o = np.array([off[0], off[1], 0.0])
    t, P = tube.intersect(b, axis, o, radius)
    ahead = float((P[0] - o) @ axis + o @ axis)          # along the axis from the camera centre
    up, right = tube.cross_section_axes(axis)
    rel = P[0] - o; rel = rel - (rel @ axis) * axis
    clock = float(np.degrees(np.arctan2(rel @ right, rel @ up)) % 360)
    th = float(np.degrees(np.arccos(np.clip(b[0] @ axis, -1, 1))))
    return ahead, clock, th


def detect(video, tr, motion, station, cfg, log=print):
    r_cfg = cfg["regions"]
    cam = tube.FisheyeCamera(cfg["lens"]["params"])
    radius = cfg["pipe"]["diameter_cm"] / 200.0
    W, H = cfg["video"]["expected_size"]
    scale = min(1.0, r_cfg["width"] / W)
    w, h = int(round(W * scale)), int(round(H * scale))
    small = tube.FisheyeCamera([cam.fx * scale, cam.fy * scale, cam.cx * scale, cam.cy * scale, *cam.k])
    angle = np.degrees(small.theta_map(w, h))
    mask = (angle > 4) & (angle < 85) & overlay_mask(h, w, cfg["overlays"]["boxes"], scale, margin=4)
    cells = sorted(int(c) for c in r_cfg["cells_px"])     # novelty cell sizes at the work width; blobs on the finest
    cell = cells[0]
    fps = motion["fps"]
    step = max(1, int(round(fps / r_cfg["sample_hz"])))
    dup = motion["duplicate"]
    n = len(station)
    axes, offs = frame_pose(motion, n)
    table = tr["table"]
    sampled = [f for f in range(0, n, step) if f in table]
    cap = cv2.VideoCapture(str(video))
    regions, active = [], []
    t0 = time.time()
    history, prev_f = [], None
    suppressed_cells = 0
    f_index = -1
    want = set(sampled)
    for f in range(n):
        ok = cap.grab()
        if not ok:
            break
        if f not in want:
            continue
        ok, frame = cap.retrieve()
        img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        thr = list(r_cfg["novelty_z_per_scale"]) or [r_cfg["novelty_z"]] * len(cells)
        z0 = np.nan_to_num(patch_scores(img, mask, angle, cell), nan=-9)
        hot = z0 >= thr[0]
        z = z0.copy()
        for c, th in zip(cells[1:], thr[1:]):                   # coarser scales, upsampled to the finest grid
            k = c // cell
            zc = np.kron(np.nan_to_num(patch_scores(img, mask, angle, c), nan=-9), np.ones((k, k)))
            zz = np.full_like(z, -9.0); zz[:min(z.shape[0], zc.shape[0]), :min(z.shape[1], zc.shape[1])] = zc[:z.shape[0], :z.shape[1]]
            hot |= zz >= th
            z = np.fmax(z, zz)
        # camera-fixed evidence (lighting pattern, lens, attachment): cells hot in most recent samples while
        # the scene moved. Removed before linking so it cannot absorb real features passing through.
        if prev_f is not None:
            i0, p0 = table[prev_f]; i1, p1 = table[f]
            common, a0, a1 = np.intersect1d(i0, i1, return_indices=True)
            scene = float(np.median(np.linalg.norm(p1[a1] - p0[a0], axis=1))) if len(common) > 20 else 0.0
            history.append((hot.copy(), scene)); history[:] = history[-40:]
        prev_f = f
        # a cell is camera-fixed only if it stayed hot while the wall moved past it by more than
        # persist_scene_px (native): a real feature would have left the cell by then (slow creeping keeps it)
        moving = [h for h, sc in history if sc > 1.0]
        if len(moving) >= 15 and sum(sc for _, sc in history) >= r_cfg["persist_scene_px"]:
            persistent = np.mean(moving, axis=0) > 0.6
            suppressed_cells += int((hot & persistent).sum())
            hot = hot & ~persistent
        hot = hot.astype(np.uint8)
        # join fragments of one object (cells within join_cells of each other) before labelling
        jc = int(r_cfg["join_cells"])
        joined = cv2.dilate(hot, np.ones((2 * jc + 1, 2 * jc + 1), np.uint8)) if jc > 0 else hot
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        lab = lab * hot
        blobs = []
        for i in range(1, nlab):
            ys, xs = np.nonzero(lab == i)
            x0, x1 = xs.min() * cell / scale, (xs.max() + 1) * cell / scale
            y0, y1 = ys.min() * cell / scale, (ys.max() + 1) * cell / scale
            cx_, cy_ = (xs + .5) * cell / scale, (ys + .5) * cell / scale
            # outermost cell centre (largest angle from the tube axis) = wall-attachment end
            bb = cam.bearings(np.c_[cx_, cy_])
            ang = np.degrees(np.arccos(np.clip(bb @ axes[f], -1, 1)))
            j = int(np.argmax(ang))
            blobs.append(dict(frame=f, bbox=[x0, y0, x1, y1], centroid=[float(cx_.mean()), float(cy_.mean())],
                              outer=[float(cx_[j]), float(cy_[j])], peak_z=float(z[ys, xs].max()),
                              cells=int(len(xs)), zsum=float(np.clip(z[ys, xs], 0, 30).sum())))
        # link: predict each active region's bbox with the tracks, match to blobs
        ids1, xy1 = table[f]
        pos1 = {int(i): p for i, p in zip(ids1, xy1)}
        used = set()
        still = []
        for reg in active:
            last = reg["obs"][-1]
            ids0, xy0 = table[last["frame"]]
            x0, y0, x1, y1 = reg["pred_bbox"]
            inside = (xy0[:, 0] >= x0 - 20) & (xy0[:, 0] <= x1 + 20) & (xy0[:, 1] >= y0 - 20) & (xy0[:, 1] <= y1 + 20)
            d = [pos1[int(i)] - p for i, p in zip(ids0[inside], xy0[inside]) if int(i) in pos1]
            shift = np.median(d, axis=0) if len(d) >= 3 else np.zeros(2)
            pb = np.array([x0, y0, x1, y1]) + np.r_[shift, shift]
            best, best_d = None, np.inf
            for j, b in enumerate(blobs):
                if j in used:
                    continue
                bx = np.array(b["bbox"])
                ix = max(0, min(pb[2], bx[2]) - max(pb[0], bx[0])) * max(0, min(pb[3], bx[3]) - max(pb[1], bx[1]))
                dist = np.hypot(*(np.array(b["centroid"]) - 0.5 * (pb[:2] + pb[2:])))
                if (ix > 0 or dist < r_cfg["link_px"]) and dist < best_d:
                    best, best_d = j, dist
            if best is not None:
                used.add(best)
                moved = float(np.hypot(*(np.array(blobs[best]["centroid"]) - np.array(last["centroid"]))))
                reg.setdefault("shifts", []).append((float(np.hypot(*shift)), moved))
                reg["obs"].append(blobs[best]); reg["pred_bbox"] = blobs[best]["bbox"]; reg["miss"] = 0
                still.append(reg)
            else:
                reg["miss"] += 1; reg["pred_bbox"] = pb.tolist()
                (still if reg["miss"] <= 2 else regions).append(reg)
        for j, b in enumerate(blobs):
            if j not in used:
                still.append(dict(obs=[b], pred_bbox=b["bbox"], miss=0))
        active = still
        if len(regions) % 200 == 0 and f % 900 == 0:
            log(f"  regions: frame {f} ({time.time() - t0:.0f} s)")
    cap.release()
    regions.extend(active)
    regions = [r for r in regions if len(r["obs"]) >= r_cfg["min_views"]]
    for r in regions:
        sh = np.array(r.get("shifts", [(0.0, 0.0)]))
        scene = sh[:, 0].sum()
        # the scene moved but the blob did not: overlay, illumination pattern, lens dirt, attachment
        c = np.array([o["centroid"] for o in r["obs"]])
        spread = float(np.hypot(*(np.percentile(c, 95, axis=0) - np.percentile(c, 5, axis=0))))
        r["camera_fixed"] = bool(scene > 150 and (sh[:, 1].sum() < 0.25 * scene or spread < 0.15 * scene))
    log(f"  {len(regions)} linked regions with >= {r_cfg['min_views']} observations ({time.time() - t0:.0f} s)")
    log(f"  {sum(r['camera_fixed'] for r in regions)} regions are camera-fixed (scene moved, blob did not); "
        f"{suppressed_cells} persistently hot cell-samples suppressed before linking")
    return locate_all(regions, cam, axes, offs, station, radius, fps, nonwall_frames(motion, n),
                      cfg["motion"]["band_split_deg"][0])


def nonwall_frames(motion, n):
    flag = np.zeros(n, bool)
    for it in motion["intervals"]:
        if it["validity"] != "consistent":
            flag[it["k0"]:it["k1"] + 1] = True
    return flag


def locate_all(regions, cam, axes, offs, station, radius, fps, nonwall=None, inner_deg=20.0):
    out = []
    for reg in regions:
        rows = []
        for o in reg["obs"]:
            f = o["frame"]
            a_out, clock, th = ray_station(cam, o["outer"], axes[f], offs[f], radius)
            a_cen, clock_c, th_c = ray_station(cam, o["centroid"], axes[f], offs[f], radius)
            rows.append((f, station[f], a_out, clock, th, a_cen, clock_c))
        R_ = np.array(rows)
        s_cam, a = R_[:, 1], R_[:, 2]
        ok = np.isfinite(a) & (a > 0) & (a < 40 * radius)
        info = dict(frames=[int(f) for f in R_[:, 0]], t0=float(R_[0, 0] / fps), t1=float(R_[-1, 0] / fps),
                    n_obs=int(len(rows)), peak_z=float(np.percentile([o["peak_z"] for o in reg["obs"]], 80)),
                    max_cells=int(max(o["cells"] for o in reg["obs"])), obs=reg["obs"],
                    camera_fixed=reg.get("camera_fixed", False))
        if info["camera_fixed"]:
            info.update(station_m=None, method="camera-fixed artefact",
                        reason="stays still in the image while the wall moves past (overlay, lighting, lens or attachment)")
        elif ok.sum() >= 3:
            s_proj = s_cam[ok] + a[ok]
            info.update(station_m=float(np.median(s_proj)), station_lo=float(np.percentile(s_proj, 15)),
                        station_hi=float(np.percentile(s_proj, 85)),
                        clock_deg=circular_mean_deg(R_[ok, 3]),
                        camera_station_range=[float(s_cam.min()), float(s_cam.max())],
                        view_distance_m=[float(a[ok].min()), float(a[ok].max())])
            # radial position from how the wall projection overshoots as the camera approaches
            base = np.ptp(s_cam[ok])
            info["radial"] = None
            if base >= 0.03 and ok.sum() >= 5:
                A = np.c_[s_cam[ok], np.ones(ok.sum())]
                (slope, icpt), res, *_ = np.linalg.lstsq(A, a[ok], rcond=None)
                rho = -slope
                fit = np.sqrt(np.mean((A @ [slope, icpt] - a[ok]) ** 2))
                if 0.8 < rho < 6 and fit < 0.25 * np.median(a[ok]):
                    info["radial"] = dict(r_over_R=float(1 / rho), station_m=float(icpt / rho), baseline_m=float(base),
                                          fit_m=float(fit))
            info["method"] = "wall attachment estimated"
            # a region whose viewing angle hardly changes while the camera travels is far ahead or frontal
            # (tube end, obstruction face): its wall projection is meaningless
            th_range = np.ptp(R_[:, 4])
            frontal_share = float(np.mean(nonwall[R_[:, 0].astype(int)] & (R_[:, 4] < inner_deg + 8))) if nonwall is not None else 0.0
            if info["radial"] is None and frontal_share >= 0.5 and R_[:, 4].max() < 30.0:
                info.update(method="frontal surface ahead", station_m=None,
                            reason=f"{frontal_share * 100:.0f} % of its views are in the central band while the motion "
                                   "stage found a non-wall surface ahead (end face or obstruction)",
                            beyond_m=float(s_cam.max()))
            elif np.ptp(s_cam) > 0.05 and th_range < 4.0:
                info.update(method="frontal surface ahead", station_m=None,
                            reason=f"viewing angle changed {th_range:.1f} deg while the camera moved "
                                   f"{np.ptp(s_cam) * 100:.0f} cm: not on the side wall",
                            beyond_m=float(s_cam.max()))
            elif info["radial"] and info["radial"]["r_over_R"] < 0.8:
                info["method"] = "inside the bore (radial estimate)"
                st = info["radial"]["station_m"]
                # interval from the line fit: fit residual mapped through R/r, at least 1 cm
                half = max(0.01, info["radial"]["fit_m"] * info["radial"]["r_over_R"])
                info.update(station_m=st, station_lo=st - half, station_hi=st + half)
        else:
            info.update(station_m=None, method="image evidence only",
                        reason="no usable wall intersection (frontal surface or too few observations)")
        out.append(info)
    return out


def covisible_merge(regs, px=40):
    """Regions seen side by side in the same frames (touching boxes in >= 3 shared frames) are one object."""
    parent = list(range(len(regs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    by_frame = {}
    for i, r in enumerate(regs):
        for o in r["obs"]:
            by_frame.setdefault(o["frame"], []).append((i, o["bbox"]))
    touch = {}
    for f, items in by_frame.items():
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                (i, A), (j, B) = items[a], items[b]
                if A[0] - px <= B[2] and B[0] - px <= A[2] and A[1] - px <= B[3] and B[1] - px <= A[3]:
                    key = (min(i, j), max(i, j)); touch[key] = touch.get(key, 0) + 1
    for (i, j), c in touch.items():
        if c >= 3:
            parent[root(i)] = root(j)
    groups = {}
    for i in range(len(regs)):
        groups.setdefault(root(i), []).append(regs[i])
    out = []
    for members in groups.values():
        if len(members) == 1:
            out.append(members[0]); continue
        best = max(members, key=lambda r: r["peak_z"] * np.sqrt(r["n_obs"]))
        m = dict(best)
        m["frames"] = sorted({f for r in members for f in r["frames"]})
        m["obs"] = sorted([o for r in members for o in r["obs"]], key=lambda o: o["frame"])
        m["n_obs"] = len(m["frames"]); m["t0"] = min(r["t0"] for r in members); m["t1"] = max(r["t1"] for r in members)
        m["peak_z"] = max(r["peak_z"] for r in members); m["parts"] = len(members)
        if any(r["method"] == "frontal surface ahead" for r in members) and best["method"] != "inside the bore (radial estimate)":
            fr = [r for r in members if r["method"] == "frontal surface ahead"][0]
            m.update(method=fr["method"], station_m=None, reason=fr["reason"], beyond_m=fr.get("beyond_m"))
        out.append(m)
    return out


def merge_and_rank(regs, turn_frame, cfg, log=print):
    """Merge co-visible parts; merge same-pass overlaps; link insertion/withdrawal; rank."""
    n0 = len(regs)
    regs = covisible_merge(regs)
    def pass_of(r):
        mid = np.median(r["frames"])
        return "insertion" if mid < turn_frame[0] else ("withdrawal" if mid > turn_frame[1] else "turnaround")
    for r in regs:
        r["pass"] = pass_of(r)
        r["evidence"] = float(min(r["peak_z"], 40) * np.sqrt(min(r["n_obs"], 30) / 3.0))
    artefacts = [r for r in regs if r["method"] == "camera-fixed artefact"]
    regs = [r for r in regs if r["method"] != "camera-fixed artefact"]
    placed = [r for r in regs if r["station_m"] is not None]
    unplaced = [r for r in regs if r["station_m"] is None]
    findings = []
    for p in ("insertion", "turnaround", "withdrawal"):
        group = sorted([r for r in placed if r["pass"] == p], key=lambda r: -r["evidence"])
        merged = []
        for r in group:
            for m in merged:
                ds = abs(r["station_m"] - m["station_m"])
                dc = abs((r["clock_deg"] - m["clock_deg"] + 180) % 360 - 180)
                # fragments of one object are seen at the same time; two objects at one station need not be
                overlap = r["t0"] <= m["t1"] + 1.0 and m["t0"] <= r["t1"] + 1.0
                if ds < 0.03 and dc < 45 and overlap:
                    m["members"].append(r); m["evidence"] += 0.25 * r["evidence"]
                    m["obs"] = sorted(m["obs"] + r["obs"], key=lambda o: o["frame"])
                    m["frames"] = sorted(set(m["frames"]) | set(r["frames"]))
                    m["t0"], m["t1"] = min(m["t0"], r["t0"]), max(m["t1"], r["t1"])
                    break
            else:
                merged.append(dict(r, members=[r]))
        findings.extend(merged)
    # cross-pass links
    ins = [f for f in findings if f["pass"] == "insertion"]
    wd = [f for f in findings if f["pass"] == "withdrawal"]
    for f in ins:
        cand = [g for g in wd if "linked" not in g and abs(g["station_m"] - f["station_m"]) < 0.06
                and abs((g["clock_deg"] - f["clock_deg"] + 180) % 360 - 180) < 60]
        if cand:
            g = min(cand, key=lambda g: abs(g["station_m"] - f["station_m"]))
            f["linked"] = g; g["linked"] = f
    out = []
    for f in findings:
        if f["pass"] == "withdrawal" and "linked" in f:
            continue                                          # reported with its insertion partner
        both = "linked" in f
        out.append(dict(f, seen_on_both=both, rank_score=f["evidence"] + (0.5 * f["linked"]["evidence"] if both else 0)))
    for u in unplaced:
        out.append(dict(u, members=[u], seen_on_both=False, rank_score=u["evidence"] * 0.8))
    out.sort(key=lambda f: -f["rank_score"])
    for a in artefacts:
        out.append(dict(a, members=[a], seen_on_both=False, rank_score=-1.0))
    for i, f in enumerate(out):
        f["fid"] = i                                          # stable id: local results and the viewer use it
    log(f"  {n0} regions ({len(regs)} after co-visibility merge) -> {len(out)} findings ({sum(f['seen_on_both'] for f in out)} seen on both passes, "
        f"{len(unplaced)} without a wall station, {len(artefacts)} camera-fixed artefacts listed last)")
    return out
