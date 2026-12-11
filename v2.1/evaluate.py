"""Score a run against independently surveyed landmarks (evaluation data never enters the mapper).

    python evaluate.py RUN_DIR --survey survey.csv --entrance-time 0.0 [--baseline V201_DIR ...] [--gate 0.05]

survey.csv (one row per landmark; the cap/end as its own row with kind=cap):
    landmark_id, kind, station_m, clock_h, visible_on
    station_m: distance from the tube entrance; clock_h optional (looking downstream, 12 = up as the camera
    sees it); visible_on: insertion / withdrawal / both (optional).
--entrance-time: video time at which the camera lens is at the entrance (survey station 0). Establish it from
    the video (first frame inside the tube); it is the only link between the two origins. Without it the
    script fits one common offset over all matched landmarks and says so (that offset then uses
    evaluation data and the axial errors are relative only).

Matching is one-to-one (Hungarian) between findings with a station and landmarks, gate --gate (default
0.05 m axial) and, when both sides have a clock, 2 h. With dense findings a gate can be met by chance: the
table shows how many findings fall inside the gate for each landmark. Confirm matches by eye in the viewer
(review buttons, landmark id in the note) before quoting top-k numbers. The cap is scored separately. Every landmark is listed, including misses.
Duplicates = extra findings within 5 cm of a matched landmark on the same pass.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def load_v21(run):
    rows = list(csv.DictReader(open(run / "findings.csv", encoding="utf-8")))
    traj = list(csv.DictReader(open(run / "trajectory.csv", encoding="utf-8")))
    rep = json.loads((run / "report.json").read_text())
    key = f"station_{rep['trajectory_used']}_m"
    t = np.array([float(r["time_s"]) for r in traj]); s = np.array([float(r[key]) for r in traj])
    F = [dict(rank=int(r["rank"]), station=float(r["station_m"]) if r["station_m"] else None,
              clock=float(r["clock_h_image_relative"]) if r["clock_h_image_relative"] else None, pass_=r["pass"],
              method=r["position_method"], local=r["local_3d"]) for r in rows]
    return F, t, s, rep


def load_v201(run):
    ev = json.loads((run / "events.json").read_text())["events"]
    od = list(csv.DictReader(open(run / "odometry.csv", encoding="utf-8")))
    t = np.array([float(r["time_s"]) for r in od]); s = np.array([float(r["station_m"]) for r in od])
    ev = sorted(ev, key=lambda e: -e["score"])
    F = [dict(rank=i + 1, station=e["xyz_m"][0], clock=e["clock_hours"][0], pass_="", method=e["position_method"],
              local=e["local"].get("status", "")) for i, e in enumerate(ev)]
    return F, t, s, {}


def match(F, L, offset, gate=0.05):
    placed = [f for f in F if f["station"] is not None]
    if not placed or not L:
        return {}
    C = np.full((len(L), len(placed)), 1e6)
    for i, l in enumerate(L):
        for j, f in enumerate(placed):
            ds = abs(f["station"] - offset - l["station"])
            dc = 0.0
            if l["clock"] is not None and f["clock"] is not None:
                dc = abs((f["clock"] - l["clock"] + 6) % 12 - 6)
                if dc > 2:
                    continue
            if ds <= gate:
                C[i, j] = ds + 0.01 * dc + 1e-4 * f["rank"]
    ri, ci = linear_sum_assignment(C)
    return {L[i]["id"]: placed[j] for i, j in zip(ri, ci) if C[i, j] < 1e5}


def evaluate(F, t, s, L, entrance_time, label, gate=0.05):
    lines = [f"### {label}"]
    if entrance_time is not None:
        offset = float(np.interp(entrance_time, t, s)); how = f"entrance at t = {entrance_time:.2f} s -> station offset {offset:+.3f} m"
    else:
        offset = 0.0
        for _ in range(3):
            m = match(F, L, offset, gate=0.30)
            if m:
                offset = float(np.median([m[l["id"]]["station"] - l["station"] for l in L if l["id"] in m]))
        how = f"no entrance time: one common offset fitted on matched landmarks ({offset:+.3f} m); axial errors are RELATIVE"
    lines.append(how)
    walls = [l for l in L if l["kind"] != "cap"]
    m = match(F, walls, offset, gate)
    lines.append("| landmark | survey station m | finding rank | finding station m | axial error cm | clock error h | findings within gate | method | local 3-D |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    errs = []
    for l in walls:
        f = m.get(l["id"])
        near = sum(1 for g in F if g["station"] is not None and abs(g["station"] - offset - l["station"]) <= gate)
        if f is None:
            lines.append(f"| {l['id']} | {l['station']:.3f} | MISSED | | | | {near} | | |")
            continue
        e = (f["station"] - offset - l["station"]) * 100; errs.append(abs(e))
        ce = "" if (l["clock"] is None or f["clock"] is None) else f"{abs((f['clock'] - l['clock'] + 6) % 12 - 6):.1f}"
        lines.append(f"| {l['id']} | {l['station']:.3f} | {f['rank']} | {f['station'] - offset:.3f} | {e:+.1f} | {ce} | {near} | {f['method']} | {f['local']} |")
    ranks = sorted(f["rank"] for f in m.values())
    dup = 0
    for f in m.values():
        dup += sum(1 for g in F if g is not f and g["station"] is not None and abs(g["station"] - f["station"]) < 0.05
                   and g["pass_"] == f["pass_"] and g["rank"] <= 20)
    lines.append(f"\nLandmarks found in top 10: {sum(r <= 10 for r in ranks)}/{len(walls)}, top 20: {sum(r <= 20 for r in ranks)}/{len(walls)}, "
                 f"anywhere: {len(ranks)}/{len(walls)}; median |axial error| {np.median(errs) if errs else float('nan'):.1f} cm; "
                 f"duplicate reviews among top 20: {dup}")
    caps = [l for l in L if l["kind"] == "cap"]
    if caps:
        lines.append(f"Cap: closest camera approach {float(s.max()) - offset:.3f} m from entrance vs surveyed cap {caps[0]['station']:.3f} m "
                     f"(difference = remaining distance + trajectory error)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--survey", type=Path, required=True)
    ap.add_argument("--entrance-time", type=float)
    ap.add_argument("--baseline", type=Path, action="append", default=[])
    ap.add_argument("--output", type=Path)
    ap.add_argument("--gate", type=float, default=0.05, help="axial matching gate in metres")
    args = ap.parse_args()
    L = []
    for r in csv.DictReader(open(args.survey, encoding="utf-8-sig")):
        L.append(dict(id=r["landmark_id"], kind=(r.get("kind") or "").strip().lower(), station=float(r["station_m"]),
                      clock=float(r["clock_h"]) if r.get("clock_h", "").strip() else None))
    F, t, s, rep = load_v21(args.run)
    out = [evaluate(F, t, s, L, args.entrance_time, f"v2.1 ({rep['trajectory_used']})", args.gate)]
    for b in args.baseline:
        Fb, tb, sb, _ = load_v201(b)
        out.append(evaluate(Fb, tb, sb, L, args.entrance_time, f"baseline {b.name}", args.gate))
    text = "\n\n".join(out)
    print(text)
    (args.output or args.run / "evaluation.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
