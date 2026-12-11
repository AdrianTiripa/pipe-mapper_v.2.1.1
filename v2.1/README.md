# Pipe Mapper v2.1.1

**v2.1.1 adds one input: known distances for a recording** (`v2.1/recordings/<video name>.toml`, section
`[anchors]`). Everything else is v2.1.0. See "Known distances" below.

Offline mapper + local viewer for L09D2 in-tube recordings. v2.1 answers three operator questions:
where the camera went (and when that estimate is trustworthy), what distinct places deserve inspection,
and whether a finding can be verified from the source video on both passes.

## Run it (Windows, Anaconda Prompt, from the folder that holds `read_cable.py`)

```bat
conda activate pipe-mapper
pip install -r v2.1\requirements.txt
python run_v21.py "%USERPROFILE%\Desktop\Pipe_Mapper_L09D2\videos\Slow_Marks_Centered_1.avi"
start "" "runs\Slow_Marks_Centered_1\v2.1_cable\viewer.html"
```

| Command | Purpose |
|---|---|
| `python run_v21.py VIDEO --no-cable` | Vision + revisits only. Output goes to `runs\VIDEO\v2.1` |
| `python run_v21.py VIDEO --no-local` | Skip COLMAP for a quick re-run |
| `python run_v21.py VIDEO --no-anchors` | Ignore `v2.1\recordings\<video>.toml` (known distances) |
| Run the same command again | Unchanged stages come from `cache\`, which is keyed by inputs and code version |
| `python v2.1\make_viewer.py runs\VIDEO\v2.1_cable v2.1\config\l09d2_tube.toml VIDEO` | Rebuild only the viewer from an existing result, with no tracking |
| `python v2.1\audit.py VIDEO --output runs\VIDEO\audit` | Pixel-chain audit, once per camera |
| `python v2.1\evaluate.py runs\VIDEO\v2.1_cable --survey survey.csv --entrance-time T --baseline runs\VIDEO\v2.0.1 --baseline runs\VIDEO\v2.0.1_cable` | Score against your survey |

The viewer uses the v2.0.1 page and controls: 3-D pipe (tube points + local models), unrolled wall,
station over time with counter dots, finding table with thumbnails, source-video panel ("Show observing
frame", "Follow video"), landmark review export. Load the recording with the file chooser; nothing is uploaded.
Findings without a wall station (frontal surfaces, camera-fixed artefacts) are listed under "without a
reliable 3-D placement". `findings.csv`, `trajectory.csv` and `disagreements.csv` hold the full v2.1 detail.

**Record from the camera's native .MOV, not a VLC capture.** The VLC capture repeats a frame about every
sixth frame (727 exact duplicates here). v2.1 detects and skips them, but their timestamps are not capture
times.

## What changed, and why

Each row gives the failure found in v2.0.1, the change, and the measurement that would show the change is wrong.

| v2.0.1 failure (diagnosed on this recording) | v2.1 change | Measurement that would falsify it |
|---|---|---|
| Per-pair tilt and offset absorbed axial motion: the solver returned 0.78× the simple centred estimate. Distance to the end opening over 62–68 s was 29.7 cm; the solver measured 18.9 cm. | Tilt prior centred on the measured focus of expansion. Tilt and offset shared over 2 s windows. | `motion_intervals.csv`: fit / centred ratio (now 0.97). The end-disk check (diagnostic only) |
| The fixed 2 px residual limit rejected 78% of pairs moving > 4 mm. Those pairs carried 42% of insertion travel and 80% of withdrawal travel. | Gate relative to image motion, plus sd inflation instead of hard rejection. Residual level does not bias dz here: the fit/centred ratio is flat up to 0.3× motion. | Fit/centred ratio against residual/motion in `motion_intervals.csv` |
| The guided matcher returned no matches when its bootstrap failed (624 pairs; median 152 raw matches available). | Multi-frame KLT tracks with no gating guide. Keyframes are motion-adaptive (≥ 10 px or survival < 60%). | Intervals with "too few tracks" |
| The lens model under-reads motion in the image corners: the band above 46° reads about a third of the inner bands. | Motion uses tracks at 12–44° from the tube axis. | Per-band steps in `motion_intervals.csv` (`band_dz` in cache) |
| End cap and cross-bore objects were treated as side wall. | Side-wall validity test: inner and middle bands must agree, otherwise the inner band is excluded and the gate is stricter. | Intervals flagged "non-wall surface in view" around 66–88 s |
| The counter is not a precise 0.1 m sensor: steps alternate 0.1 / 0.2 m, so a quantized reading was treated as an exact interval. The gap filler put up to 19.7 cm into one frame. | Cable rows only at transitions, used absolutely: reading = station + origin + slack. Slack is a robust random walk. Repeated readings are not rows. | `disagreements.csv`: the slack event at the cap (76.5–78.1 s) and rejected readings |
| Withdrawal vision under-reads relative to insertion (slope 0.76 on verified revisits). Root cause not identified. | Image-only revisit verification: monotone reverse-order path, essential-matrix inliers, distinctiveness margin, cylinder-model offset. One vision scale per pass. | Held-out test: constrain with half the revisits, test on the other half (below) |
| One unusual track = one candidate. The 0:58 hole had z = 20–23 but was split over 12 groups (9 cm spread) and ranked 86th of 790. Three of the 8 COLMAP slots went to the cap and two to one instant at 13.4 s. | Findings are regions linked across frames by the tracks, with a wall attachment from the outermost pixel. Camera-fixed lighting cells are suppressed before linking: the hole was being absorbed into one of them. Co-visibility and same-pass merges; insertion and withdrawal linking. Local budget goes to distinct places. | Hole rank and fragment count; `findings.csv` duplicates |
| Mid-air objects were projected onto the far wall. | A radial estimate from how the wall projection overshoots as the camera approaches (r/R). Frontal surfaces get no wall station. | r/R for wall marks should be ≈ 1 |
| A fixed count of local reconstructions (top-N by rank) left most of a long pipe uncovered. | Spacing rule: in rank order, one model per ±`local_spacing_diameters` (default 2 D) and per set of frames (a finding sharing ≥ 50 % of its frames with a chosen one is skipped). Skipped findings are checked inside the neighbouring model. `local_max = 0` = no cap. | Findings left without any local result |
| A local wall model was reported as if it showed the anomaly. | 3-D points count only if they project inside the finding's footprint in ≥ 3 frames. Implied diameter is checked. The whole local model goes to the viewer (up to 5,000 points), scaled by camera travel, or by the known radius when the camera barely moved or travel implies an implausible diameter (flagged low confidence). | `report.json` local section |

## Results on Slow_Marks_Centered_1 (same frames for every column)

| Question | v2.0.1 vision | v2.0.1 cable | v2.1 vision + revisits | v2.1 cable + revisits (default) |
|---|---|---|---|---|
| Farthest station, and when | 1.06 m @ 85.7 s | 4.08 − 1.17 = 2.91 m @ 79.9 s | 2.01 m @ 70.5 s | 2.24 m @ 69.6 s (sd ≈ 0.13) |
| Closest approach by end-disk size (diagnostic) | ≈ 71 s | ≈ 71 s | ≈ 71 s | ≈ 71 s |
| Return to start (should be ≈ 0; visual check shows the same screw view) | +0.83 m | +0.20 m | +0.05 m | −0.06 m |
| Largest single-frame step | 0.5 cm (held gaps) | 19.7 cm | 1.5 cm | 1.9 cm |
| Insertion/withdrawal disagreement on held-out verified revisits | — | — | 15.4 cm → 1.4 cm | 13.8 cm → 1.6 cm |
| Candidates or findings | 588 | 790 (155 from the cap period) | — | 286 (92 seen on both passes, 172 placed) |
| The 0:58 hole | ranked 86th, 12 fragments over 9 cm, no 3-D | | | ranked 10th and 17th (two parts), 1.88–1.92 m on both passes |
| By-eye check list (13 views of 9 features, `tune/devlabels.py`) | — | — | — | 13/13 found, 12 in the top 20, 8 in the top 10 (before tuning: 10/13, 7, 4) |
| Local 3-D | 8 attempts (3 cap, 2 same instant), all "low confidence" | | | 10 models one per ±2 diameters (8 verified, 2 no model); 33 more findings checked inside a neighbouring model |

Sensitivity: with 1,200 instead of 900 revisit features, 35 revisits verify instead of 29, and the peak
station moves from 2.24 m to 2.34 m and the hole from 1.90 m to 1.99 m. Both shifts are within the reported
station sd (0.12–0.13 m there). Absolute station is the least certain output.

The insertion scale with cable is 1.09–1.15 depending on revisit count. The end-disk size check gives
≈ 1.16 independently: vision with the 7.5 cm radius reads about 10–15% short. Likely causes are lens model
error or the tube's true inner diameter; recalibrate with the board at the image corners.

Runtime on this cloud test machine (2 CPU cores): tracks 130 s, motion 78 s, revisits 275 s, fusion 3 s,
regions 42 s, local 185 s, viewer about 70 s (unrolled wall); about 880 s in total. v2.0.1 took 4,402 s on your machine. A cached
re-run that only rebuilds the viewer takes seconds (`make_viewer.py`).


## Known distances (v2.1.1)

A recording file holds facts known independently of the video. The lab file:

```toml
# v2.1/recordings/Slow_Marks_Centered_1.toml
[anchors]
distances = [[0.0, 71.0, 2.50, 0.03]]   # lens at 0.0 s -> lens at cap contact (71.0 s): 2.50 m +- 0.03
```

`run_v21.py` picks it up by video name (`run.py --recording FILE` directly). Only `[anchors]` is allowed there;
survey stations of the landmarks you want to score must never go into it.

How it is used (`fusion.run`): the first solve runs without the anchor. Between the two moments the station
change is split into the part carried by that pass's scaled vision steps (V·κ) and the rest (G: unmeasured
intervals, cable). The pass scale then gets a prior κ = (d − G)/V ± sd/V and the graph is solved again. The
anchor corrects the vision scale; it does not stretch unmeasured intervals. A first version that added the
anchor as a plain station row put 44% of the correction into loose gap rows near frame 0 (the camera
"moved" 6.7 cm in the first 2 s instead of 1 cm) and turned insertion screw-1 into a "frontal surface";
that version was not shipped. `report.json` → `summary.<variant>.anchors` lists, for each anchor, the
distance before and after, and the split into V·κ and G.

Result on Slow_Marks_Centered_1, scored against the six surveyed fixture stations, spacing only (no fitted
origin; `tune/survey_spacing.py`):

| Default trajectory (cable + revisits) | v2.1.0 | v2.1.1 with the anchor |
|---|---|---|
| First → last fixture vs survey (218.5 cm) | −8.7% | −1.3% |
| Largest consecutive-spacing error | 12.1 cm | 7.8 cm (cross object → hole) |
| Leave-one-out position error, median / max | 9.6 / 12.3 cm | 2.0 / 5.7 cm |
| Insertion pass scale κ | 1.086 | 1.218 |
| Anchor distance achieved | 2.21 m | 2.40 m (the cable pulls the rest back; 0.10 m anchor–cable disagreement) |
| Station at 2 s | 0.010 m | 0.011 m |
| Check list (13 views) | 13/13, top 10: 8 | 13/13, top 10: 9 |

Sensitivity (station-row experiment, same conclusion): anchor 2.45–2.55 m or contact at 69.6 s instead of
71.0 s moves the span error within −3.3% … −0.1%. One anchor fixes the overall scale only. The
segment-to-segment error remains: vision alone reads 0.65× (cross object → hole) to 1.0× of the surveyed
spacing.

Frame 0 of this recording is already inside the tube. The exit at 144.2 s is a yank (lens from inside to past
the rim in about 6 frames) with no motion measured, so the exit cannot serve as an anchor end without an
unknown 0–30 cm.

## Still failing / not shown

* **Detection was tuned on this recording,** against my own by-eye check list, not your survey
  (`tune/deveval.py`). Changes: 15 px novelty cells for small features, a stricter threshold for that
  scale, joining adjacent hot cells, a camera-fixed filter gated by accumulated wall motion, merges only
  between regions seen at the same time, and a radius estimate taking precedence over the frontal-surface
  label. Both screws are now found (ranks 4 and 18). Confirm on a second recording before relying on it.
* **Seams cause false positives.** About 7 of the top 24 findings are spiral seam lines in the cardboard.
  The wire seen at 18 s ranks 2nd on insertion, but its withdrawal view (rank 100) is not linked to it.
* **Withdrawal reads about 24% short against the end disk, and 0.76× insertion.** Revisits correct it,
  but the cause is unidentified. Hypotheses to test: camera attitude while pulled, tube motion, lens.
* **Absolute scale** comes from the cable and the radius; with vision alone it is about 10–15% short.
  With a known distance (v2.1.1 anchors) the surveyed span is within −1.3%, but the scale still varies
  from segment to segment (0.65–1.0× with vision alone), and the anchor and the cable disagree by 0.10 m.
* **Clock positions are image-relative.** Roll is not measured.
* **Ranking still contains seam and glare boxes**, and the cap appears as several findings.
* **Not yet verified on another recording.** Settings were developed on this one; freeze them and run
  `evaluate.py` on a second recording before trusting any number above.
