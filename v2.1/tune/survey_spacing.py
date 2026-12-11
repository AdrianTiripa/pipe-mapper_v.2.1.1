"""Score v2.1 finding stations against the six surveyed fixture stations, with no fitted origin.

The mapper's station 0 is the camera at the first frame; the survey's 0 is the tube entrance. Their offset is
unknown, so the primary metric is the error in the SPACING between consecutive fixtures (offset cancels).

Which finding is which fixture comes from the by-eye labels (tune/devlabels.py), not from station proximity,
so a station error cannot pick its own match.

    python tune/survey_spacing.py runs/VIDEO/v2.1_cable   (needs cache/regions.pkl from that run)
"""
import csv, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from devlabels import LABELS
from deveval import caught

# Survey stations (cm from entrance), as quoted in the review. Mapping to labels is my assumption from the
# fixture order: screw, black mark, thick screw, cross-pipe object, torn hole, last loop.
SURVEY = [
    ("screw-1",           21.5,  "screw-1 (insertion)",          "screw-1 (withdrawal)"),
    ("first black mark",  51.0,  "wire+flake 18s",               "wire+flake (withdrawal)"),
    ("thick screw",      101.5,  "flap with screw head 28-32s",  None),
    ("cross-pipe object",161.5,  "cross-wire top attachment",    "cross-wire (withdrawal)"),
    ("torn hole",        211.5,  "torn hole (insertion)",        "torn hole (withdrawal)"),
    ("last black loop",  240.0,  "wire loop near cap",           None),
]

run = sys.argv[1]
F = pickle.load(open(os.path.join(run, "cache", "regions.pkl"), "rb"))
F = F["value"] if isinstance(F, dict) and "value" in F else F
label_at = {n: (fr, x, y) for n, fr, x, y in LABELS}

traj = list(csv.DictReader(open(os.path.join(run, "trajectory.csv"))))
variants = ["station_vision_m", "station_vision_revisit_m", "station_fused_m", "station_fused_revisit_m"]
T = {v: np.array([float(r[v]) for r in traj]) for v in variants}
best = "station_fused_revisit_m"


def own_obs_match(f, fr, x, y, pad=40, df=15):
    """Match on the finding's OWN observations (not its linked partner), so each pass is scored separately."""
    for o in f["obs"]:
        if abs(o["frame"] - fr) <= df:
            x0, y0, x1, y1 = o["bbox"]
            if x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad:
                return True
    return False


def pick(label):
    """Highest-ranked finding with a station whose own observations cover the label."""
    fr, x, y = label_at[label]
    for rank, f in enumerate(F, 1):
        if f.get("station_m") is not None and own_obs_match(f, fr, x, y):
            return rank, f
    return None, None


def station_in_variant(f, v):
    """Shift the object station by the variant-vs-best camera difference at the finding's median frame [est]."""
    fm = int(np.median(f["frames"]))
    return f["station_m"] + (T[v][fm] - T[best][fm])


rows = []
for name, s_cm, lab_in, lab_wd in SURVEY:
    r_in, f_in = pick(lab_in)
    r_wd, f_wd = pick(lab_wd) if lab_wd else (None, None)
    rows.append(dict(name=name, survey=s_cm / 100, rank_in=r_in, f_in=f_in, rank_wd=r_wd, f_wd=f_wd))

print("Fixture identities from by-eye labels; stations in m from the first camera frame (fused_revisit).")
print(f"{'fixture':18s} {'survey':>7s} {'rank':>5s} {'est_in':>7s} {'[lo,hi]':>14s} {'sd_cam':>7s} {'rank_wd':>7s} {'est_wd':>7s}")
for r in rows:
    f = r["f_in"]; g = r["f_wd"]
    fm = int(np.median(f["frames"])) if f else None
    sd = float(traj[fm]["sd_fused_revisit_m"]) if f else np.nan
    print(f"{r['name']:18s} {r['survey']:7.3f} {r['rank_in'] or '-':>5} "
          f"{(f['station_m'] if f else np.nan):7.3f} "
          f"{('[%.3f,%.3f]' % (f['station_lo'], f['station_hi'])) if f else '':>14s} {sd:7.3f} "
          f"{r['rank_wd'] or '-':>7} {(g['station_m'] if g else np.nan):7.3f}")

print("\nSpacing between consecutive fixtures (offset-free). Error = estimate - survey, cm.")
hdr = "".join(f"{v.replace('station_', '').replace('_m', ''):>16s}" for v in variants)
print(f"{'interval':38s} {'survey':>7s}{hdr}")
errs = {v: [] for v in variants}
for a, b in zip(rows, rows[1:]):
    ds = (b["survey"] - a["survey"]) * 100
    line = f"{a['name'] + ' -> ' + b['name']:38s} {ds:7.1f}"
    for v in variants:
        de = (station_in_variant(b["f_in"], v) - station_in_variant(a["f_in"], v)) * 100
        errs[v].append(de - ds)
        line += f"{de:9.1f} ({de - ds:+5.1f})"
    print(line)

print("\nSummary per trajectory variant (insertion stations):")
S = np.array([r["survey"] for r in rows])
for v in variants:
    E = np.array([station_in_variant(r["f_in"], v) for r in rows])
    e = np.array(errs[v])
    span_est, span_srv = E[-1] - E[0], S[-1] - S[0]
    # scale of estimated against surveyed spacing (least squares through 0 on all pairwise differences)
    dS = (S[:, None] - S[None, :])[np.triu_indices(len(S), 1)]
    dE = (E[:, None] - E[None, :])[np.triu_indices(len(S), 1)]
    k = float(dE @ dS / (dS @ dS))
    # leave-one-out offset: for each fixture, origin fitted on the other five (scale 1), then its error
    loo = [E[i] - (S[i] + np.mean(np.delete(E - S, i))) for i in range(len(S))]
    print(f"  {v:28s} spacing err: median |e| {np.median(np.abs(e)):4.1f} cm, max |e| {np.max(np.abs(e)):4.1f} cm; "
          f"first->last {span_est * 100:6.1f} vs {span_srv * 100:6.1f} cm ({(span_est / span_srv - 1) * 100:+5.1f}%); "
          f"scale k {k:.3f}; LOO abs err median {np.median(np.abs(loo)) * 100:4.1f} cm, max {np.max(np.abs(loo)) * 100:4.1f} cm; "
          f"implied lens offset at frame 0 (survey - est, mean) {np.mean(S - E) * 100:5.1f} cm")

print("\nInsertion vs withdrawal for the same fixture (both passes, fused_revisit):")
for r in rows:
    if r["f_in"] is not None and r["f_wd"] is not None:
        print(f"  {r['name']:18s} in {r['f_in']['station_m']:.3f} (rank {r['rank_in']})  wd {r['f_wd']['station_m']:.3f} "
              f"(rank {r['rank_wd']})  diff {(r['f_wd']['station_m'] - r['f_in']['station_m']) * 100:+.1f} cm")
