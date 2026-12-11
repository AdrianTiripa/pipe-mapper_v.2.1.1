"""Build viewer.html in the v2.0.1 viewer format (same page, same controls) from a v2.1 run.

The page is viewer_template.html (the v2.0.1 template; only titles and legend wording changed). This module
converts v2.1 results into the v2.0.1 data layout:
  summary, stations (+ counter), strip (unrolled wall), path (camera in the pipe), events (= v2.1 findings with
  a wall station), unresolved (findings without one), tube_points (wall shape samples), notes.

Rebuild only the viewer for an existing result (no tracking):
    python make_viewer.py <output folder> [profile.toml] [video]
"""
import base64
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import common
import tube
import unroll_wall

HERE = Path(__file__).resolve().parent
VERSION = 3


def jpg64(img, q=82):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def running_median(x, n):
    h = n // 2
    return np.array([np.median(x[max(0, i - h):i + h + 1]) for i in range(len(x))])


def frame_poses(mo, n):
    """Per-frame pose (tx, ty, ox, oy) and a status (0 = inside an accepted motion interval, 2 = not)."""
    pose = np.zeros((n, 4)); status = np.full(n, 2); filled = np.full(n, 2)
    for it in mo["intervals"]:
        a = it["foe_axis"]; p = np.array([a[0] / a[2], a[1] / a[2], 0.0, 0.0])
        if np.isfinite(it["pose"]).all():
            p = np.asarray(it["pose"], float)
        sl = slice(it["k0"], it["k1"] + 1)
        pose[sl] = p
        if it["accepted"]:
            status[sl] = 0; filled[sl] = 0
        elif it["reason"] and it["reason"].startswith("fit residual") and it["validity"] == "consistent":
            filled[sl] = np.minimum(filled[sl], 1)
    status[np.asarray(mo["duplicate"], bool)] = 2            # exact repeats add nothing to the wall image
    return pose, status, filled


def unrolled(video, cfg, pose, status, station, log):
    shim = dict(cfg)
    shim["odometry"] = {"overlay_boxes": cfg["overlays"]["boxes"]}
    odo = dict(frames=np.arange(len(station)), status=status, pose=pose)
    return unroll_wall.run(video, shim, odo, station, log)


def tube_points(tr, mo, station, cfg, un, n_max=60000):
    """Wall shape samples: for accepted intervals that moved >= 2 mm, each track's distance from the axis
    (kappa x R) that best explains its motion (tube.shape_of_tracks), placed at its station and clock."""
    cam = tube.FisheyeCamera(cfg["lens"]["params"]); R = cfg["pipe"]["diameter_cm"] / 200
    rows = []
    for it in mo["intervals"]:
        if not it["accepted"] or abs(it["fit_dz"]) < 0.002:
            continue
        ids0, xy0 = tr["table"][it["k0"]]; ids1, xy1 = tr["table"][it["k1"]]
        common_ids, a0, a1 = np.intersect1d(ids0, ids1, return_indices=True)
        if len(common_ids) < 20:
            continue
        b0, b1 = cam.bearings(xy0[a0].astype(float)), cam.bearings(xy1[a1].astype(float))
        motion = np.r_[it["rot"], it["fit_dz"], it["lateral"]]
        kap, ahead, clock = tube.shape_of_tracks(b0, b1, np.asarray(it["pose"], float), motion, R, cam.f, [0.4, 2.0], 3.0)
        rows.append(np.c_[np.full(len(kap), station[it["k0"]]) + ahead, clock, kap])
    if not rows:
        return dict(xyz=[], rgb=[], kappa=[])
    P = np.vstack(rows)
    if len(P) > n_max:
        P = P[np.random.default_rng(0).choice(len(P), n_max, replace=False)]
    psi = np.radians(P[:, 1]); r = P[:, 2] * R
    xyz = np.c_[P[:, 0], r * np.cos(psi), r * np.sin(psi)]
    row = np.clip(((P[:, 0] - un["s_min"]) / un["ds"]).astype(int), 0, un["strip"].shape[0] - 1)
    col = np.clip((P[:, 1] / 360 * un["n_clock"]).astype(int), 0, un["n_clock"] - 1)
    bgr = np.nan_to_num(un["strip"][row, col], nan=128).clip(0, 255)
    ok = np.isfinite(xyz).all(axis=1)
    return dict(xyz=np.round(xyz[ok], 4).ravel().tolist(), rgb=bgr[ok][:, ::-1].astype(int).ravel().tolist(),
                kappa=np.round(P[ok, 2], 3).tolist())


def best_obs(f):
    return max(f["obs"], key=lambda o: o["cells"] * o["peak_z"])


def thumbnail(cap, o, width=400):
    cap.set(cv2.CAP_PROP_POS_FRAMES, o["frame"])
    ok, img = cap.read()
    if not ok:
        return None
    x0, y0, x1, y1 = map(int, o["bbox"])
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 220, 255), 4)
    cv2.circle(img, (int(o["outer"][0]), int(o["outer"][1])), 12, (0, 0, 255), 3)
    return jpg64(cv2.resize(img, (width, int(width * img.shape[0] / img.shape[1]))))


def build(out, video_name, cfg, tr, mo, fu, best, rv, findings, loc, baselines=None, video_path=None, log=print, n_events=150):
    out = Path(out)
    fps = mo["fps"]; R = cfg["pipe"]["diameter_cm"] / 200
    station = np.asarray(fu[best]["station"]); n = len(station)
    t = np.asarray(tr.get("times", np.arange(n) / fps), float)
    if len(t) != n or np.any(np.diff(t) <= 0):
        t = np.arange(n) / fps                                  # container timestamps unusable
    pose, status, filled = frame_poses(mo, n)
    # ---------------- unrolled wall (cached: it reads the video once)
    cache = out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    k_un = common.key_of(best, float(station.sum()), cfg["unroll"], VERSION, int(status.sum()))
    un, _ = common.cached(cache, "unrolled", k_un, lambda: unrolled(video_path, cfg, pose, status, station, log), log)
    strip_img = unroll_wall.to_image(un)
    cv2.imwrite(str(out / "unrolled.png"), strip_img)
    s_max = un["s_min"] + un["strip"].shape[0] * un["ds"]
    # ---------------- stations + counter
    step = max(1, n // 3000)
    src = fu.get("fused_revisit", fu.get("fused"))
    cable_t, cable_s, cable_err = [], [], None
    if src is not None and src.get("slack"):
        res = [abs(x[1] - (np.interp(x[0], np.arange(n), src["station"]) + b)) for x, (_, b) in zip(src["transitions"], src["slack"])]
        cable_err = float(np.median(res)) if res else None
        origin = src["slack"][0][1]
        cable_t = [round(float(np.interp(x[0], np.arange(n), t)), 2) for x in src["transitions"]]
        cable_s = [round(x[1] - origin, 3) for x in src["transitions"]]
    stations = dict(t=np.round(t[::step], 3).tolist(), s=np.round(station[::step], 4).tolist(),
                    filled=filled[::step].astype(int).tolist(), cable_t=cable_t, cable_s=cable_s)
    path = dict(s=np.round(station[::step], 4).tolist(), up=np.round(running_median(pose[:, 3], 25)[::step], 4).tolist(),
                right=np.round(-running_median(pose[:, 2], 25)[::step], 4).tolist())
    # ---------------- findings -> events
    cap = cv2.VideoCapture(str(video_path)) if video_path and Path(video_path).exists() else None
    events, unresolved = [], []
    nov = cfg["regions"]["novelty_z"]
    for rank, f in enumerate(findings, 1):
        o = best_obs(f)
        if f["station_m"] is None:
            unresolved.append(dict(frame=int(o["frame"]), t=round(float(t[o["frame"]]), 2), method=f["method"]))
            continue
        if len(events) >= n_events:
            continue
        lres = loc.get(f.get("fid"), {})
        verified = lres.get("outcome") == "multi-view geometry verified"
        rho = R * f["radial"]["r_over_R"] if (f.get("radial") and f["method"].startswith("inside")) else R
        psi = np.radians(f.get("clock_deg") or 0.0)
        xyz = [round(f["station_m"], 4), round(rho * np.cos(psi), 4), round(rho * np.sin(psi), 4)]
        lo, hi = f.get("station_lo", f["station_m"]), f.get("station_hi", f["station_m"])
        reasons = ["unusual wall patch"]
        if f["seen_on_both"]:
            reasons.append("seen on insertion and withdrawal" + (f" (withdrawal {f['linked']['station_m']:.3f} m)" if f.get("linked") else ""))
        if f["method"].startswith("inside"):
            reasons.append(f"inside the bore, r/R = {f['radial']['r_over_R']:.2f}")
        method = ("multi-view geometry verified (local COLMAP); station from the wall attachment" if verified
                  else f["method"])
        local = dict(status=lres.get("outcome", "not attempted (outside the local budget)")
                     + (f" — {lres['reason']}" if lres.get("reason") else "")
                     + (f"; scale from {lres['scale_source']}" if lres.get("scale_source") else "")
                     + (f" ({lres['points_on_finding']} points on the finding, {lres['registered']} frames)" if lres.get("registered") else ""))
        if lres.get("points_xyz"):
            local.update(points=lres["points_xyz"][:5000], colours=lres["points_rgb"][:5000])
        if lres.get("implied_diameter_cm"):
            local.update(implied_diameter_cm=lres["implied_diameter_cm"],
                         odometry_vs_radius_scale=lres["implied_diameter_cm"] / cfg["pipe"]["diameter_cm"])
        events.append(dict(
            id=rank, kind="wall candidate", station_m=[round(lo, 4), round(hi, 4)], centre_m=round(f["station_m"], 4),
            clock_hours=[round((f.get("clock_deg") or 0) / 30, 2)] * 2, length_m=round(hi - lo, 4),
            score=round(f["peak_z"] / nov, 2), video_time_s=round(float(t[o["frame"]]), 2), frame=f"f_{o['frame']:06d}",
            view_distance_m=round(f["station_m"] - station[o["frame"]], 4),
            evidence=dict(inward=0, outward=0, appearance=0, dark=0), max_shape_deviation=None, max_appearance_z=round(f["peak_z"], 1),
            xyz_m=xyz, position_method=method, track_count=f["n_obs"], prior_gap=False,
            observations=[dict(frame=int(b["frame"]), uv_px=[round(b["outer"][0], 1), round(b["outer"][1], 1)]) for b in f["obs"]],
            views_used=f["n_obs"], reprojection_px=lres.get("mean_reprojection_px"),
            wall_projection_scatter_m=round(hi - lo, 4), reasons=reasons, patch_novelty_z=round(f["peak_z"], 1),
            radial_departure_fraction=(round(f["radial"]["r_over_R"] - 1, 3) if f.get("radial") else None),
            local=local, thumbnail=thumbnail(cap, o) if cap is not None else None))
    if cap is not None:
        cap.release()
    # ---------------- header numbers and notes
    rep_t = {}
    if (out / "timing.json").exists():
        rep_t = json.loads((out / "timing.json").read_text())
    scales = fu[best].get("vision_scale", {})
    acc = float(np.mean([i["accepted"] for i in mo["intervals"]]))
    summ = {k: fu[k] for k in ("vision", "vision_revisit", "fused", "fused_revisit") if k in fu}
    verified_rv = sum(1 for p in rv.get("pairs", []) if p["accepted"])
    notes = [
        f"Station 0 = camera position at the first frame; positive = into the tube. Trajectory shown: {best}. "
        + "; ".join(f"{k}: farthest {float(v['station'].max()):.2f} m at {float(t[int(np.argmax(v['station']))]):.1f} s, "
                    f"end {float(v['station'][-1]):+.2f} m" for k, v in summ.items()) + ".",
        f"Station uncertainty (1 sd) is about {float(np.median(fu[best]['sd'])):.2f} m over the run "
        f"(max {float(np.max(fu[best]['sd'])):.2f} m). Absolute scale comes from the counter and the radius; vision alone reads 10-15 % short.",
        f"Assumed inner diameter {cfg['pipe']['diameter_cm']} cm; lens {cfg['lens']['model']} {cfg['lens']['params']}.",
        f"Visual motion: multi-frame tracks, keyframes chosen by image motion; {acc * 100:.0f} % of motion intervals measured "
        f"({int(np.sum(mo['duplicate']))} exact duplicate frames in this file were skipped).",
        "Counter: used only at the moments the displayed value changes, with an estimated cable origin and slack; "
        "slack events and rejected readings are listed in disagreements.csv.",
        f"Return pass: {verified_rv} insertion/withdrawal frame pairs verified from images alone; they tie the two passes together"
        + (" (pass scales " + ", ".join(f"{'insertion' if str(g) == '0' else 'withdrawal'} {v[0]:.2f}" for g, v in scales.items()) + ")" if scales else "") + ".",
        "Findings: regions tracked over many frames; position = where the region meets the wall (outermost point), "
        "not the camera position. Green = local 3-D reconstruction verified inside the finding's image footprint.",
        "Clock positions are image-relative (roll is not measured). Bends and gradient are not measured: straight tube assumed.",
        "Known misses: small screws in the dark 12 o'clock band; the list still contains seam and glare boxes.",
    ]
    if best.endswith("_contact"):
        notes[1] = "Station scale uses recorded lens travel to cap contact. Fusion diagnostics describe the original fit. Station uncertainties exclude contact-measurement error."
        notes.append(f"Calibrated lens travel {cfg['anchors']['contact'][1]:.3f} m at {cfg['anchors']['contact'][0]:g} s, relative to frame zero.")
    data = dict(
        review_id=common.key_of(video_name, best, len(findings)),
        summary=dict(video=video_name, frames=int(n), duration_s=float(t[-1]),
                     station_range_m=[float(station.min()), float(station.max())], diameter_cm=cfg["pipe"]["diameter_cm"],
                     measured_fraction=acc, cable_vs_odometry_slope=(scales.get(0, scales.get("0", [None]))[0] if scales else None),
                     cable_median_abs_error_m=cable_err, runtime_s=rep_t.get("total_s")),
        stations=stations, strip=dict(jpg=jpg64(strip_img, 80), s_min=float(un["s_min"]), s_max=float(s_max)),
        path=path, unresolved=unresolved, events=events, runs=[], anchors=[], unlisted_events=0,
        radius_m=R, notes=notes)
    data["tube_points"] = tube_points(tr, mo, station, cfg, un)
    html = (HERE / "viewer_template.html").read_text(encoding="utf-8")
    payload = json.dumps(common.to_jsonable(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    (out / "viewer.html").write_text(html.replace("__DATA__", payload), encoding="utf-8")
    log(f"  viewer: {len(events)} findings on the map, {len(unresolved)} without a wall station, "
        f"{len(data['tube_points']['kappa'])} wall shape points")


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    cache = out / "cache"
    load = lambda name: pickle.load(open(cache / f"{name}.pkl", "rb"))["value"]
    rep = json.loads((out / "report.json").read_text())
    cfg = common.load_config(sys.argv[2] if len(sys.argv) > 2 else HERE / "config" / "l09d2_tube.toml")
    video = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    if video is None or not video.exists():
        sys.exit("Give the video path as the third argument (needed for the unrolled wall and thumbnails).")
    loc = load("local") if (cache / "local.pkl").exists() else {}
    t0 = time.time()
    build(out, rep["video"], cfg, load("tracks"), load("motion"), load("fusion"), rep["trajectory_used"],
          load("revisit") if (cache / "revisit.pkl").exists() else {"pairs": []}, load("regions"), loc, None, video)
    print(f"Viewer: {out / 'viewer.html'} ({time.time() - t0:.0f} s)")
