"""Stage 6: local multi-view reconstruction of the highest-ranked DISTINCT findings, then verification that
the reconstruction contains the finding itself.

Regions are grouped and ranked first (regions.py). Which findings get their own model is set by spacing, not a
count: in rank order, a finding is skipped if it is within +/- local_spacing_diameters of one already chosen or
shares most of its frames with one; skipped findings are checked inside the neighbouring model instead.
For each chosen finding:
  frames  - frames in which the region was observed (its image footprint is known there), spread by camera
            station (>= 3 mm apart, the motion that gives parallax), sharpest first, capped at local_frames.
  COLMAP  - calibrated OPENCV_FISHEYE, lens held fixed (v2.0.1 reconstruct_clip, unchanged).
  verify  - a 3-D point counts as ON the finding only if its observations fall inside the region's image
            footprint in >= 3 frames. A model of the surrounding wall alone is reported as such.
  place   - camera centres are matched to the fused stations (scale = station travel / model travel along
            the main camera direction); the on-finding points' station is compared with the wall-attachment
            estimate (local-to-global check). The circle-fit diameter of the model is a second scale check.
Outcome labels: "multi-view geometry verified", "only surrounding wall reconstructed", "no model", with
the reason.
"""
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap

import reconstruct_clip
from common import overlay_mask
from geometry_utils import geometry

VERSION = 4


def bbox_at(finding, frame):
    obs = finding["obs"]
    j = int(np.argmin([abs(o["frame"] - frame) for o in obs]))
    return obs[j]["bbox"], abs(obs[j]["frame"] - frame)


def choose_frames(finding, station, sharpness, n_max):
    fr = sorted({o["frame"] for o in finding["obs"]})
    lo, hi = fr[0], fr[-1]
    cand = [f for f in range(lo, hi + 1) if bbox_at(finding, f)[1] <= 6]
    cand.sort(key=lambda f: -sharpness[f])
    chosen = []
    for f in cand:
        if all(abs(station[f] - station[g]) >= 0.003 for g in chosen):
            chosen.append(f)
        if len(chosen) >= n_max:
            break
    return sorted(chosen)


def points_on(best, imgs, names, finding, collect=False):
    """3-D points observed inside the finding's image footprint in >= 3 frames (reprojection error < 2 px)."""
    on, all_pts, all_rgb = [], [], []
    for pid, p in best.points3D.items():
        inside = 0
        for el in p.track.elements:
            im = imgs.get(el.image_id)
            if im is None:
                continue
            f = names.get(im.name)
            if f is None:
                continue
            uv = im.points2D[el.point2D_idx].xy
            (x0, y0, x1, y1), dist = bbox_at(finding, f)
            if dist <= 6 and x0 <= uv[0] <= x1 and y0 <= uv[1] <= y1:
                inside += 1
        if collect:
            all_pts.append(p.xyz); all_rgb.append(p.color)
        if inside >= 3 and p.error < 2.0:
            on.append((p.xyz, p.color))
    return on, all_pts, all_rgb


def run_one(video, finding, station, sharpness, cfg, out_dir, log=print):
    frames = choose_frames(finding, station, sharpness, int(cfg["regions"]["local_frames"]))
    if len(frames) < 8:
        return dict(outcome="no model", reason=f"only {len(frames)} usable frames with distinct camera stations")
    work = Path(tempfile.mkdtemp(prefix="pm21_"))
    t0 = time.time()
    try:
        (work / "images").mkdir(); (work / "masks").mkdir()
        cap = cv2.VideoCapture(str(video))
        mask = None
        names = {}
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            if mask is None:
                mask = overlay_mask(img.shape[0], img.shape[1], cfg["overlays"]["boxes"]).astype(np.uint8) * 255
            n = f"f_{f:06d}.jpg"; names[n] = f
            cv2.imwrite(str(work / "images" / n), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(work / "masks" / (n + ".png")), mask)
        cap.release()
        reconstruct_clip.THREADS = int(cfg["regions"]["local_threads"])
        calib = (cfg["lens"]["model"], [float(v) for v in cfg["lens"]["params"]])
        db, pairs = reconstruct_clip.match_features(work, calib, photometric=True)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        reconstruct_clip.reconstruct(work, out_dir, db, pairs, calibration=calib, times={n: f / 30 for n, f in names.items()})
    except Exception as exc:                                     # COLMAP failures are reported, not fatal
        return dict(outcome="no model", reason=f"COLMAP error: {exc}", frames=frames)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    best = None
    for m in sorted((out_dir / f"calibrated_{calib[0].lower()}" / "sparse").glob("*")):
        if (m / "images.bin").is_file():
            rec = pycolmap.Reconstruction(m)
            if best is None or rec.num_reg_images() > best.num_reg_images():
                best = rec
    seconds = round(time.time() - t0, 1)
    if best is None or best.num_reg_images() < 5:
        return dict(outcome="no model", reason="COLMAP registered fewer than 5 frames (little parallax or texture)",
                    frames=frames, seconds=seconds)
    imgs = {iid: im for iid, im in best.images.items() if im.has_pose}
    on, all_pts, all_rgb = points_on(best, imgs, names, finding, collect=True)
    reg = [im for im in imgs.values() if im.name in names]
    C = np.array([im.projection_center() for im in reg])
    s_cam = np.array([station[names[im.name]] for im in reg])
    res = dict(frames=frames, registered=len(reg), points=int(best.num_points3D()), points_on_finding=len(on),
               mean_reprojection_px=float(best.compute_mean_reprojection_error()), seconds=seconds)
    # placement in the pipe frame (x = station, y = up, z = right). Scale from camera travel against the fused
    # stations; if the camera hardly moved, or that scale implies an implausible diameter, from the known radius
    # (circle fit of the model's cross-sections), as v2.0.1 did. The whole model is exported, like v2.0.1.
    R = cfg["pipe"]["diameter_cm"] / 200.0
    try:
        down = np.array([im.cam_from_world().rotation.matrix().T @ [0., 1., 0.] for im in reg])
        P_all = np.array(all_pts)
        mean, B, centre, rad = geometry(P_all, C, down)
        u = (C - mean) @ B[0]
        if np.ptp(s_cam) > 0 and np.corrcoef(u, s_cam)[0, 1] < 0:
            B = np.stack([-B[0], B[1], -B[2]]); u = -u; centre = np.array([centre[0], -centre[1]])
        scale_axial = np.ptp(s_cam) / max(np.ptp(u), 1e-9) if np.ptp(s_cam) > 0.01 else None
        scale_radius = R / rad
        implied = 200 * rad * scale_axial if scale_axial else None
        res["implied_diameter_cm"] = float(implied) if implied else None
        if scale_axial and 0.7 <= implied / (200 * R) <= 1.4:
            scale, res["scale_source"] = scale_axial, "camera travel (fused stations)"
        else:
            scale = scale_radius
            res["scale_source"] = ("known radius (camera moved < 1 cm)" if not scale_axial else
                                   f"known radius (camera travel implies {implied:.1f} cm diameter: low confidence)")
        offset = float(np.median(s_cam - scale * u))
        res["_transform"] = (mean, B, centre, scale, offset)
        q = (P_all - mean) @ B.T
        xyz = np.column_stack([scale * q[:, 0] + offset, (q[:, 1:] - centre) * scale])
        rgb = np.array(all_rgb)
        keep = (np.abs(xyz[:, 0] - finding["station_m"]) < 0.25) & (np.linalg.norm(xyz[:, 1:], axis=1) < 2.5 * R)
        idx = np.flatnonzero(keep)
        if len(idx) > 5000:
            idx = np.random.default_rng(0).choice(idx, 5000, replace=False)
        res.update(points_xyz=xyz[idx].round(4).tolist(), points_rgb=rgb[idx].astype(int).tolist())
        if on:
            Pon = np.array([x for x, _ in on]); qo = (Pon - mean) @ B.T
            st = scale * qo[:, 0] + offset
            res.update(finding_station_m=float(np.median(st)),
                       finding_station_spread_m=float(np.percentile(st, 85) - np.percentile(st, 15)),
                       finding_radius_cm=float(np.median(np.linalg.norm((qo[:, 1:] - centre) * scale, axis=1)) * 100))
    except ValueError as exc:
        res["placement_note"] = str(exc)
    if len(on) >= 10:
        res["outcome"] = "multi-view geometry verified"
    else:
        res["outcome"] = "only surrounding wall reconstructed"
        res["reason"] = f"{len(on)} reconstructed points fall inside the finding's footprint in >= 3 frames (need 10)"
    log(f"  local: {res['outcome']} ({res['registered']} frames registered, {len(on)} points on the finding, {seconds} s)")
    res["_model"] = (best, imgs, names)                  # in memory only: lets neighbours be checked in this model
    return res


def choose(findings, cfg):
    """Spacing rule instead of a count: in rank order, a finding gets its own reconstruction unless it is
    within +/- local_spacing_diameters x D of one already chosen, or shares >= local_frame_overlap of its
    observation frames with one (frames do not depend on the trajectory). local_max = 0 means no limit."""
    r_cfg = cfg["regions"]
    gap = r_cfg["local_spacing_diameters"] * cfg["pipe"]["diameter_cm"] / 100.0
    chosen = []
    for f in findings:
        if f["station_m"] is None:
            continue
        fr = set(f["frames"])
        if any(abs(f["station_m"] - g["station_m"]) < gap or len(fr & set(g["frames"])) >= r_cfg["local_frame_overlap"] * len(fr)
               for g in chosen):
            continue
        chosen.append(f)
        if r_cfg["local_max"] and len(chosen) >= r_cfg["local_max"]:
            break
    return chosen


def check_neighbours(res, owner, findings, done, cfg):
    """Findings skipped by the spacing rule are checked in the nearest model that saw them (>= 3 of their
    observation frames registered in it)."""
    best, imgs, names = res["_model"]
    reg_frames = set(names.values())
    out = {}
    for f in findings:
        if f["fid"] in done or f["fid"] == owner["fid"]:
            continue
        if len(reg_frames & set(f["frames"])) < 3:
            continue
        on, _, _ = points_on(best, imgs, names, f)
        r = dict(shared_from=owner["fid"], registered=res["registered"], points=res["points"], points_on_finding=len(on),
                 implied_diameter_cm=res.get("implied_diameter_cm"), scale_source=res.get("scale_source"))
        r["outcome"] = ("multi-view geometry verified" if len(on) >= 10 else "only surrounding wall reconstructed")
        r["reason"] = (f"checked in the local model built for finding #{owner['fid'] + 1}"
                       + ("" if len(on) >= 10 else f"; {len(on)} points inside its footprint (need 10)"))
        if on and res.get("_transform"):
            mean, B, centre, scale, offset = res["_transform"]
            q = (np.array([x for x, _ in on]) - mean) @ B.T
            r["finding_station_m"] = float(np.median(scale * q[:, 0] + offset))
        out[f["fid"]] = r
    return out


def run(video, findings, station, sharpness, cfg, out_root, log=print):
    try:
        pycolmap.logging.minloglevel = 2
    except AttributeError:
        pass
    chosen = choose(findings, cfg)
    log(f"  local: {len(chosen)} reconstructions (spacing {cfg['regions']['local_spacing_diameters']} D, frame overlap "
        f"< {cfg['regions']['local_frame_overlap']:.0%}): stations " + ", ".join(f"{f['station_m']:.2f}" for f in sorted(chosen, key=lambda f: f["station_m"])))
    out = {}
    for f in chosen:
        res = run_one(video, f, station, sharpness, cfg, Path(out_root) / f"finding_{f['fid']:03d}", log)
        if "_model" in res:
            for k, v in check_neighbours(res, f, findings, set(out) | {g["fid"] for g in chosen}, cfg).items():
                if k not in out or out[k]["points_on_finding"] < v["points_on_finding"]:
                    out[k] = v
        res.pop("_model", None); res.pop("_transform", None)   # pycolmap objects are not cached
        out[f["fid"]] = res
    shared = sum(1 for v in out.values() if "shared_from" in v)
    log(f"  local: {len(chosen)} models; {shared} further findings checked in a neighbouring model")
    return out
