"""Add a ranked review panel to a completed Pipe Mapper v2.1.1 viewer.

Place next to run_v21.py. Use only region caches produced by your own mapper.
"""
import argparse
import base64
import csv
import html
import json
import math
import os
import pickle
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def observations(finding):
    rows = list(finding["obs"])
    if finding.get("linked"):
        rows.extend(finding["linked"]["obs"])
    return rows


def samples(rows, station, spacing):
    # Choose strong observations first, with a cap on very large footprints.
    ordered = sorted(rows, key=lambda o: o["peak_z"] * min(o["cells"], 4)**0.25,
                     reverse=True)
    picked = []
    for obs in ordered:
        s = station[obs["frame"]]
        if all(abs(s - station[p["frame"]]) >= spacing for p in picked):
            picked.append(obs)
            if len(picked) == 4:
                break
    return picked


def contrast(features, valid, box):
    """Robust feature difference between the footprint and its immediate surround."""
    h, w = valid.shape
    x, y, r, b = box
    pad = max(6, min(30, round(0.4 * max(r-x, b-y))))
    left, top = max(0, x-pad), max(0, y-pad)
    right, bottom = min(w, r+pad), min(h, b+pad)
    ring = valid[top:bottom, left:right].copy()
    ring[y-top:b-top, x-left:r-left] = False
    outside = features[top:bottom, left:right][ring]
    inside = features[y:b, x:r][valid[y:b, x:r]]
    if len(outside) < 24 or len(inside) < 4:
        return None
    centre = np.median(outside, axis=0)
    scale = np.maximum(1.4826 * np.median(abs(outside-centre), axis=0), [5, 3, 3, 4])
    def distances(pixels):
        return np.max(abs(pixels-centre)/scale, axis=1)
    # Compare like percentiles: naturally mottled surroundings raise the baseline.
    gap = np.percentile(distances(inside), 95) - np.percentile(distances(outside), 95)
    return float(1 - math.exp(-max(0, gap)/3))


def preview(img, box):
    h, w = img.shape[:2]
    x, y, r, b = box
    pad = max(15, (r-x)//2, (b-y)//2)
    left, top = max(0, x-pad), max(0, y-pad)
    crop = img[top:min(h,b+pad), left:min(w,r+pad)].copy()
    cv2.rectangle(crop,(x-left,y-top),(r-left-1,b-top-1),(30,210,250),1)
    ratio = min(1, 240/max(crop.shape[:2]))
    crop = cv2.resize(crop, None, fx=ratio, fy=ratio)
    ok, buf = cv2.imencode(".jpg", crop)
    if not ok:
        raise ValueError("Could not encode review crop")
    return base64.b64encode(buf).decode("ascii")


def score_video(video, findings, stations, cfg, mask_fn):
    pending = defaultdict(list)
    scores = [[] for _ in findings]
    spacing = cfg["pipe"]["diameter_cm"]/100 * 0.25
    for i, f in enumerate(findings):
        for o in samples(observations(f), stations, spacing):
            pending[o["frame"]].append((i,o))
    cap = cv2.VideoCapture(str(video))
    try:
        for frame in range(max(pending, default=-1)+1):
            if not cap.grab():
                raise ValueError(f"Video ended before requested frame {frame}")
            if frame not in pending:
                continue
            ok, img = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode frame {frame}")
            H,W = img.shape[:2]
            scale = min(1, cfg["regions"]["width"]/W)
            img = cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            h,w = img.shape[:2]
            valid = mask_fn(h,w,cfg["overlays"]["boxes"],scale,margin=4)
            lab = cv2.cvtColor(img,cv2.COLOR_BGR2LAB).astype(np.float32)
            light = lab[:,:,0]
            edge = np.hypot(cv2.Sobel(light,-1,1,0),cv2.Sobel(light,-1,0,1))/8
            features = np.dstack((lab,edge))
            for i,o in pending[frame]:
                box = np.rint(np.asarray(o["bbox"])*scale).astype(int)
                box = np.clip(box,0,[w,h,w,h])
                if box[2]<=box[0] or box[3]<=box[1]:
                    continue
                local = contrast(features,valid,box)
                wide = 1-math.exp(-max(0,o["peak_z"])/10)
                strength = 0.75*(local or 0) + 0.25*wide
                scores[i].append((strength,frame,preview(img,box)))
    finally:
        cap.release()
    results = []
    for f,views in zip(findings,scores):
        if not views:
            raise ValueError(f"No usable observation for finding {f['fid']}")
        views.sort(reverse=True)
        # Three additional separated positions can increase priority by at most 15%.
        bonus = 0.05 * sum(v[0] for v in views[1:4])
        priority = views[0][0] + bonus + (0.05 if f["seen_on_both"] else 0)
        results.append((priority,views[0][1],views[0][2]))
    return results


def overlaps(a,b):
    area = lambda z: (z[2]-z[0])*(z[3]-z[1])
    inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter >= 0.4 * (area(a)+area(b)-inter)


def groups_for(findings, scores):
    boxes = []
    for f in findings:
        table = defaultdict(list)
        for o in observations(f):
            table[o["frame"]].append(o["bbox"])
        boxes.append(table)

    def duplicate(i,j):
        a,b = findings[i],findings[j]
        if any(f.get("station_m") is None or f.get("clock_deg") is None for f in (a,b)):
            return False
        if abs(a["station_m"]-b["station_m"]) > 0.05:
            return False
        if abs((a["clock_deg"]-b["clock_deg"]+180)%360-180) > 90:
            return False
        hits = 0
        for t in boxes[i].keys() & boxes[j].keys():
            if any(overlaps(x,y) for x in boxes[i][t] for y in boxes[j][t]):
                hits += 1
                if hits >= 2:
                    return True
        return False

    order = sorted(range(len(findings)),key=lambda i: (
        findings[i]["method"]=="camera-fixed artefact", -scores[i][0], i))
    groups = []
    for i in order:
        for group in groups:
            if all(duplicate(i,j) for j in group):
                group.append(i)
                break
        else:
            groups.append([i])
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video",type=Path)
    ap.add_argument("--work",type=Path)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    sys.path.insert(0,str(root/"v2.1"))
    import common
    video = args.video.resolve(strict=True)
    out = args.work or root/"runs"/video.stem/"v2.1_cable"
    original = (out/"viewer.html").read_text(encoding="utf-8")
    report = json.loads((out/"report.json").read_text(encoding="utf-8"))
    if report["sha256"] != common.file_sha256(video):
        raise ValueError("Selected video differs from the recording used for this run")
    cfg = common.load_config(root/"v2.1/config/l09d2_tube.toml")
    with (out/"cache/regions.pkl").open("rb") as fh:
        findings = pickle.load(fh)["value"]
    with (out/"trajectory.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    station = [float(r["station_"+report["trajectory_used"]+"_m"]) for r in rows]
    if len(findings)!=report["findings"]["total"]:
        raise ValueError("Region cache and completed report disagree")
    scores = score_video(video,findings,station,cfg,common.overlay_mask)
    groups = groups_for(findings,scores)
    data = json.JSONDecoder().raw_decode(original.split('id="data" type="application/json">',1)[1])[0]
    mapped = {e["id"] for e in data["events"]}

    def card(i):
        priority,frame,crop = scores[i]
        event = i+1
        t = float(rows[frame]["time_s"])
        station_m = findings[i].get("station_m")
        pos = "unplaced" if station_m is None else f"{station_m:.2f} m"
        action = (f'<button onclick="select({event})">Select on map</button>' if event in mapped else '')
        method = html.escape(findings[i]["method"])
        return (f'<img width="120" alt="Observation crop" src="data:image/jpeg;base64,{crop}"> '
                f'Finding {event} · priority {priority:.3f} · {pos} · {method} · {t:.2f} s '
                f'{action} <button onclick="rankSeek({t})">See frame</button>')

    items = []
    for group in groups:
        extra = ''
        if len(group)>1:
            extra = f'<details><summary>{len(group)-1} possible duplicates</summary>'
            extra += ''.join('<p>'+card(i)+'</p>' for i in group[1:])+'</details>'
        items.append('<li>'+card(group[0])+extra+'</li>')
    panel = (f'<section><h2>Ranked findings</h2><p>{len(groups)} review groups from {len(findings)} findings. '
             'Priority combines local contrast, wider patch novelty and repeat views. Camera-fixed artefacts appear last. '
             'Finding numbers match the original review. Load the source video below to seek.</p>'
             '<ol>'+''.join(items)+'</ol></section>')
    js = """<script>function rankSeek(t){
      const v=document.getElementById('video3d');
      if(!v.currentSrc){document.getElementById('videoFile').scrollIntoView();return;}
      v.pause();v.currentTime=t;v.scrollIntoView({block:'center'});
    }</script>"""
    if '<main>' not in original or '</body>' not in original:
        raise ValueError("Unexpected viewer layout")
    # Put the list after the overview; use a collapsible panel to keep the map accessible.
    panel = panel.replace('<h2>Ranked findings</h2>',
                          '<details open><summary><strong>Ranked findings</strong></summary>',1)
    panel = panel.replace('<ol>','<ol style="max-height:55vh;overflow:auto">',1).replace('</ol>','</ol></details>',1)
    output = original.replace('<main>','<main>'+panel,1).replace('</body>',js+'</body>',1)
    dest = out/"viewer_rank_findings.html"
    with tempfile.NamedTemporaryFile(dir=out,delete=False,mode="w",encoding="utf-8") as tmp:
        try:
            tmp.write(output)
            tmp.close()
            os.replace(tmp.name,dest)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
    print(f"{len(findings)} findings -> {len(groups)} review groups. Viewer: {dest}")


if __name__=="__main__":
    main()
