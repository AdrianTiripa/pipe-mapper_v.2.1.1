"""Pipe Mapper v2.1: trajectory you can audit, findings you can verify.

Stages (each cached under <output>/cache, keyed by its inputs and code version; an unchanged stage is reused):
  tracks   multi-frame KLT tracks, duplicate frames skipped, camera-fixed cells masked     (tracking.py)
  motion   keyframe intervals measured against the cylinder, validity + uncertainty         (motion.py)
  vision   station from vision alone                                                        (fusion.py)
  revisit  insertion <-> withdrawal associations verified from images                       (revisit.py)
  fusion   station from vision + cable transitions (+ slack) + verified revisits            (fusion.py)
  regions  findings as regions over many frames, located on the wall or flagged            (regions.py)
  local    COLMAP on the top distinct findings, verified against their footprints          (local.py)
Then the exports and viewer.html (make_viewer.py).

Example (Windows, Anaconda Prompt, from the folder that holds read_cable.py):
  python run_v21.py "%USERPROFILE%\\Desktop\\Pipe_Mapper_L09D2\\videos\\Slow_Marks_Centered_1.avi"
or directly:
  python v2.1\\run.py --video VIDEO --config v2.1\\config\\l09d2_tube.toml --output runs\\NAME\\v2.1 ^
         --cable-readings runs\\NAME\\ocr\\...\\cable_readings.csv
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

import common
import fusion
import local
import make_viewer
import motion
import regions
import revisit
import tracking


def read_readings(paths):
    out = {}
    for p in paths:
        with open(p, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                m = re.fullmatch(r"f_(\d+)\.jpg", row["image_name"].strip())
                if m and row.get("cable_m", "").strip():
                    out[int(m.group(1))] = float(row["cable_m"])
    return sorted(out.items())


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cable-readings", type=Path, action="append", default=[])
    ap.add_argument("--baseline", type=Path, action="append", default=[],
                    help="v2.0.1 odometry.csv to overlay in the viewer (repeatable)")
    ap.add_argument("--recording", type=Path, help="per-recording facts, e.g. [anchors]; merged after the camera profile")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-local", action="store_true", help="skip COLMAP (fast re-runs)")
    args = ap.parse_args()
    t_start = time.time()
    out = args.output.resolve()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()

    cfg = common.load_config(args.config, args.set, args.recording)
    readings_paths = [str(p) for p in args.cable_readings] or cfg["cable"]["readings"]
    log(f"Pipe Mapper v{common.VERSION}  video {args.video.name}  output {out}")
    digest = common.file_sha256(args.video)
    readings = read_readings(readings_paths) if readings_paths else []
    rd_hash = common.key_of([common.file_sha256(p) for p in readings_paths])
    timing = {}
    k_tr = common.key_of(digest, cfg["lens"], cfg["overlays"], cfg["tracking"], tracking.VERSION)
    tr, timing["tracks_s"] = common.cached(cache, "tracks", k_tr, lambda: tracking.track_video(args.video, cfg, log), log, args.force)
    k_mo = common.key_of(k_tr, cfg["pipe"], cfg["motion"], motion.VERSION)
    mo, timing["motion_s"] = common.cached(cache, "motion", k_mo, lambda: motion.solve(tr, cfg, log), log, args.force)
    k_v = common.key_of(k_mo, cfg["cable"], "vision", fusion.VERSION)
    vis, timing["vision_s"] = common.cached(cache, "vision", k_v, lambda: fusion.run(mo, [], cfg, (), log), log, args.force)
    station_v = vis["vision"]["station"]
    rv = {"pairs": []}
    if cfg["revisit"]["enabled"]:
        k_rv = common.key_of(k_v, cfg["revisit"], revisit.VERSION)
        rv, timing["revisit_s"] = common.cached(
            cache, "revisit", k_rv,
            lambda: {k: v for k, v in revisit.run(args.video, mo, station_v, cfg, log).items() if k != "precomputed"},
            log, args.force)
    verified = [p for p in rv["pairs"] if p["accepted"]]
    # known distances between two moments of the recording ([anchors] in the profile), times -> frames
    t_frames = np.asarray(tr["times"], float)
    if len(t_frames) != len(tr["frames"]) or np.any(np.diff(t_frames) <= 0):
        t_frames = np.arange(len(tr["frames"])) / mo["fps"]
    anchors = [(int(np.argmin(np.abs(t_frames - ta))), int(np.argmin(np.abs(t_frames - tb))), float(d), float(sd))
               for ta, tb, d, sd in cfg["anchors"]["distances"]]
    for fa, fb, d, sd in anchors:
        log(f"[anchors] s(frame {fb}) - s(frame {fa}) = {d:.3f} +- {sd:.3f} m")
    k_fu = common.key_of(k_v, rd_hash, cfg["cable"], fusion.VERSION, [(p["frame_insertion"], p["frame_withdrawal"], p["dz"]) for p in verified],
                         anchors)
    fu, timing["fusion_s"] = common.cached(cache, "fusion", k_fu, lambda: fusion.run(mo, readings, cfg, verified, log, anchors), log, args.force)
    best = next(k for k in ("fused_revisit", "fused", "vision_revisit", "vision") if k in fu)
    contact = cfg["anchors"]["contact"]
    calibration = None
    if contact:
        tc, travel = map(float, contact)
        if not (t_frames[0] < tc <= t_frames[-1] and np.isfinite(travel) and travel > 0):
            raise ValueError("Contact needs an in-video time and positive measured lens travel")
        raw = np.asarray(fu[best]["station"], dtype=float)
        displacement = float(np.interp(tc, t_frames, raw) - raw[0])
        if not np.isfinite(displacement) or displacement <= 0.001:
            raise ValueError("Cannot calibrate a non-positive contact displacement")
        factor = travel / displacement
        calibration = dict(source=best, time_s=tc, travel_m=travel, raw_m=displacement, factor=factor)
        corrected = dict(fu[best], station=(raw - raw[0]) * factor, sd=np.asarray(fu[best]["sd"]) * factor)
        best += "_contact"
        fu[best] = corrected
        log(f"[contact] {tc:g} s: {displacement:.3f} m -> {travel:.3f} m, scale {factor:.5f}")
    station = fu[best]["station"]
    log(f"[trajectory] using '{best}'")
    k_rg = common.key_of(k_fu, best, cfg["regions"], regions.VERSION)

    if calibration:
        k_rg = common.key_of(k_rg, calibration)

    def do_regions():
        regs = regions.detect(args.video, tr, mo, station, cfg, log)
        near = np.flatnonzero(station >= station.max() - 0.03)
        return regions.merge_and_rank(regs, (int(near[0]), int(near[-1])), cfg, log)
    findings, timing["regions_s"] = common.cached(cache, "regions", k_rg, do_regions, log, args.force)
    loc = {}
    if not args.no_local:
        k_lo = common.key_of(k_rg, {k: v for k, v in cfg["regions"].items() if k.startswith("local")}, local.VERSION)
        loc, timing["local_s"] = common.cached(
            cache, "local", k_lo, lambda: local.run(args.video, findings, station, tr["sharpness"], cfg, out / "local", log),
            log, args.force)

    # ------------------------------------------------------------------ exports
    fps = mo["fps"]
    n = len(station)
    t = np.asarray(tr["times"], float)
    if len(t) != n or np.any(np.diff(t) <= 0):
        t = np.arange(n) / fps
    variants = [k for k in ("vision", "vision_revisit", "fused", "fused_revisit") if k in fu]
    if calibration:
        variants.append(best)
    cab = dict(readings)
    write_csv(out / "trajectory.csv",
              ["frame", "time_s", "duplicate_frame"] + [f"station_{k}_m" for k in variants] + [f"sd_{best}_m", "cable_display_m"],
              [[f, f"{t[f]:.3f}", int(mo["duplicate"][f])] + [f"{fu[k]['station'][f]:.4f}" for k in variants]
               + [f"{fu[best]['sd'][f]:.4f}", cab.get(f, "")] for f in range(n)])
    write_csv(out / "motion_intervals.csv",
              ["frame0", "frame1", "t0_s", "t1_s", "tracks", "image_motion_px", "dz_fit_m", "dz_centred_m", "sd_m",
               "residual_px", "accepted", "reason", "validity", "quadrants"],
              [[it["k0"], it["k1"], f"{it['t0']:.3f}", f"{it['t1']:.3f}", it["n_used"], f"{it['image_motion_px']:.1f}",
                f"{it['fit_dz']:.5f}", f"{it['centred']:.5f}", f"{it['sd']:.5f}", f"{it['resid_px']:.2f}", int(it["accepted"]),
                it["reason"] or "", it["validity"], " ".join(map(str, it["quadrants"]))] for it in mo["intervals"]])
    if readings:
        f_ = fu.get("fused_revisit", fu.get("fused"))
        write_csv(out / "cable_fusion.csv", ["time_s", "displayed_m", "fused_station_m", "origin_plus_slack_m"],
                  [[f"{tt:.2f}", "", f"{np.interp(tt * fps, np.arange(n), f_['station']):.4f}", f"{b:.4f}"] for tt, b in f_["slack"]])
        write_csv(out / "disagreements.csv", ["kind", "t0_s", "t1_s", "detail"],
                  [[d["kind"], f"{d['t0']:.2f}", f"{d['t1']:.2f}", json.dumps({k: v for k, v in d.items() if k not in ('kind', 't0', 't1')})]
                   for d in f_["disagreements"]])
    write_csv(out / "revisits.csv", ["t_insertion_s", "t_withdrawal_s", "matches", "inliers", "quadrants", "accepted", "reason",
                                     "dz_withdrawal_minus_insertion_m", "sd_m"],
              [[f"{p['t_insertion']:.2f}", f"{p['t_withdrawal']:.2f}", p["matches"], p["inliers"], p["quadrants"], int(p["accepted"]),
                p["reason"] or "", f"{p.get('dz', float('nan')):.4f}", f"{p.get('sd', float('nan')):.4f}"] for p in rv["pairs"]])
    rows = []
    for i, f in enumerate(findings):
        lres = loc.get(f.get("fid"), {})
        rows.append([i + 1, f["pass"], f"{t[min(f['frames'])]:.2f}", f"{t[max(f['frames'])]:.2f}", f["n_obs"], f"{f['peak_z']:.1f}",
                     "" if f["station_m"] is None else f"{f['station_m']:.3f}",
                     "" if f["station_m"] is None else f"{f['station_lo']:.3f}", "" if f["station_m"] is None else f"{f['station_hi']:.3f}",
                     "" if f.get("clock_deg") is None else f"{f['clock_deg'] / 30:.1f}",
                     f["method"], f.get("reason", ""), int(f["seen_on_both"]),
                     "" if not f.get("radial") else f"{f['radial']['r_over_R']:.2f}", lres.get("outcome", ""), lres.get("reason", "")])
    write_csv(out / "findings.csv", ["rank", "pass", "t0_s", "t1_s", "observations", "novelty_z80", "station_m", "station_lo_m",
                                     "station_hi_m", "clock_h_image_relative", "position_method", "note", "seen_on_both_passes",
                                     "r_over_R", "local_3d", "local_3d_reason"], rows)
    timing["total_s"] = time.time() - t_start
    report = dict(version=common.VERSION, video=args.video.name, sha256=digest, trajectory_used=best, contact_calibration=calibration,
                  station_origin="camera position at the first frame (station 0); positive = downstream (into the tube)",
                  clock_convention="0/12 h = image up projected on the cross-section, clockwise looking downstream; image-relative "
                                   "(roll is not measured)",
                  summary={k: dict(span_m=float(np.ptp(fu[k]["station"])), max_m=float(fu[k]["station"].max()),
                                   t_max_s=float(t[int(np.argmax(fu[k]["station"]))]), end_m=float(fu[k]["station"][-1]),
                                   end_sd_m=float(fu[k]["sd"][-1]), max_step_m=float(np.abs(np.diff(fu[k]["station"])).max()),
                                   pass_scales=fu[k]["vision_scale"], rows=fu[k]["rows"],
                                   anchors=fu[k].get("anchors", [])) for k in variants},
                  motion=dict(intervals=len(mo["intervals"]), accepted_fraction=float(np.mean([i["accepted"] for i in mo["intervals"]])),
                              duplicate_frames=int(np.sum(mo["duplicate"])), camera_fixed_cells=int(tr["static_cells"])),
                  revisits=dict(path=len(rv["pairs"]), verified=len(verified)),
                  findings=dict(total=len(findings), placed=sum(f["station_m"] is not None for f in findings),
                                both_passes=sum(f["seen_on_both"] for f in findings)),
                  local={str(k): {kk: vv for kk, vv in v.items() if kk not in ("points_xyz", "points_rgb")} for k, v in loc.items()},
                  timing={k: round(v, 1) for k, v in timing.items()})
    (out / "report.json").write_text(json.dumps(common.to_jsonable(report), indent=2), encoding="utf-8")
    make_viewer.build(out, args.video.name, cfg, tr, mo, fu, best, rv, findings, loc, args.baseline, args.video, log)
    timing["total_s"] = time.time() - t_start
    (out / "timing.json").write_text(json.dumps({k: round(v, 1) for k, v in timing.items()}, indent=2))
    log("Timing: " + ", ".join(f"{k} {v:.0f} s" for k, v in timing.items()))
    log(f"Viewer: {out / 'viewer.html'}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(1)
