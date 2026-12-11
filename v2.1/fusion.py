"""Stage 3: station along the tube from visual increments, the cable counter and verified revisits.

Measurements (all as differences, never as absolute positions; the origin is the camera at the first frame):
  vision  s(k1) - s(k0) = dz            sd from the fit, one row per accepted keyframe interval
          rejected intervals that still have well-spread tracks contribute the centred-camera median with an
          inflated sd; intervals without usable tracks contribute only a random walk (gap_sigma_m_per_s)
  cable   c_i = s(tau_i) + b_i + e_i          one row per TRANSITION of the displayed reading
          tau_i: time the displayed value changed (midpoint of the two OCR samples). Repeated identical
          readings carry no new information and are not rows. A transition reversed within 2 s (display
          dithering at a rounding boundary) is merged with its reversal. e_i: display rounding (sd
          sigma_transition_m). Each reading is used once and absolute (not differenced), so rounding errors do
          not telescope into false precision.
          b_i: cable origin + slack. It is a random walk b_i - b_(i-1) ~ slack_step_m between transitions,
          with a Cauchy loss: slow slack changes are cheap, a sudden slack event (snag, cable paid out at the
          cap) is allowed but penalised and reported. If b were free per row the cable would carry no
          information; if b were constant the trajectory would inherit every counter error. The cable rows
          themselves also have a Cauchy loss (OCR misreads).
  revisit s_insertion(k) - s_withdrawal(j) = dz_kj (optional, from revisit.py)
  anchor  s(k_b) - s(k_a) = d                 (optional, [anchors] distances in the profile) a distance known
          independently of the video, e.g. the lens travel from frame 0 to cap contact in a tube of known
          length. Applied as a prior on the vision scale of the pass that contains both moments, NOT as a
          station row: solve once without it, split s(k_b) - s(k_a) into the scaled vision part V and the
          rest G (gap / cable-driven), set kappa = (d - G) / V +- sd / V, solve again. As a plain station row
          the extra length went mostly into the loosest rows (unmeasured intervals near frame 0). One anchor
          fixes the overall scale; it cannot remove scale errors that vary along the run.

Solved as weighted linear least squares with iteratively re-weighted cable rows. The covariance of the
normal equations gives a station sd for every node; where neither sensor constrains motion the sd grows.
"""
import numpy as np

VERSION = 4


def transitions(readings, fps, merge_s=2.0):
    """readings: sorted list of (frame, value). Returns list of (frame_float, value_after, value_before)."""
    out = []
    for (f0, v0), (f1, v1) in zip(readings[:-1], readings[1:]):
        if abs(v1 - v0) > 1e-6:
            out.append([0.5 * (f0 + f1), v1, v0])
    merged = []
    for tr in out:
        if merged and abs(tr[1] - merged[-1][2]) < 1e-6 and (tr[0] - merged[-1][0]) / fps < merge_s:
            merged.pop()                       # reversal of the previous transition: net zero, drop both
            continue
        merged.append(tr)
    return merged


class Graph:
    def __init__(self, nodes):
        self.nodes = np.asarray(nodes, float)          # frame indices (sorted)
        self.rows, self.rhs, self.sig, self.kind, self.meta = [], [], [], [], []
        self.n_extra = 0                                # extra unknowns (cable origin / slack), after the nodes

    def new_var(self):
        self.n_extra += 1
        return len(self.nodes) + self.n_extra - 1

    def at(self, frame):
        """Linear interpolation weights of a (fractional) frame between nodes."""
        j = int(np.clip(np.searchsorted(self.nodes, frame) - 1, 0, len(self.nodes) - 2))
        u = float(np.clip((frame - self.nodes[j]) / (self.nodes[j + 1] - self.nodes[j]), 0, 1))
        return {j: 1 - u, j + 1: u}

    def add(self, plus, minus, value, sigma, kind, meta=None):
        row = {}
        for j, w in plus.items():
            row[j] = row.get(j, 0) + w
        for j, w in minus.items():
            row[j] = row.get(j, 0) - w
        self.rows.append(row); self.rhs.append(value); self.sig.append(sigma); self.kind.append(kind); self.meta.append(meta)

    def solve(self, robust_kinds=("cable", "slack"), c=2.0, rounds=10, scale_groups=None, fix_first_scale=False,
              kappa_prior=None):
        """Weighted least squares with Cauchy re-weighting of cable rows (sparse).

        scale_groups: optional array (one entry per row, -1 = none) assigning vision rows to a pass. Each
        group gets a free scale kappa_g multiplying its vision steps (radius / lens / direction-dependent
        error). Identifiability: kappa ratios between passes need revisit rows; absolute kappa needs cable
        rows over long spans. fix_first_scale pins group 0 at 1 (vision-only + revisits)."""
        from scipy.sparse import csr_matrix, diags
        from scipy.sparse.linalg import spsolve
        n = len(self.nodes) + self.n_extra
        n_nodes = len(self.nodes)
        groups = sorted({g for g in scale_groups if g >= 0}) if scale_groups is not None else []
        free = [g for g in groups if not (fix_first_scale and g == groups[0])]
        col = {g: n + i for i, g in enumerate(free)}
        m = n + len(free)
        r_i, c_i, v_i = [], [], []
        b = np.r_[self.rhs, 0.0].astype(float)
        for i, row in enumerate(self.rows):
            for j, w in row.items():
                r_i.append(i); c_i.append(j); v_i.append(w)
            if scale_groups is not None and scale_groups[i] in col:
                r_i.append(i); c_i.append(col[scale_groups[i]]); v_i.append(-self.rhs[i]); b[i] = 0.0
        r_i.append(len(self.rows)); c_i.append(0); v_i.append(1.0)          # origin: station 0 at the first node
        n_rows = len(self.rows) + 1
        prior_sig = []
        for gk, (val, psd) in (kappa_prior or {}).items():                  # kappa_g = val +- psd (from anchors)
            if gk in col:
                r_i.append(n_rows); c_i.append(col[gk]); v_i.append(1.0)
                b = np.r_[b, val]; prior_sig.append(psd); n_rows += 1
        A = csr_matrix((v_i, (r_i, c_i)), shape=(n_rows, m))
        sg = np.r_[self.sig, 1e-6, prior_sig]
        robust = np.r_[[k in robust_kinds for k in self.kind], False, [False] * len(prior_sig)]
        w = np.ones(len(b))
        for _ in range(rounds):
            W = diags(w / sg ** 2)
            N = (A.T @ W @ A).tocsc()
            x = spsolve(N + diags(np.full(m, 1e-12)), A.T @ (W @ b))
            r = (A @ x - b) / sg
            w = np.where(robust, 1 / (1 + (r / c) ** 2), 1.0)
        W = diags(w / sg ** 2)
        N = (A.T @ W @ A).toarray()
        cov = np.linalg.inv(N + np.eye(m) * 1e-12)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        self.kappa = {g: (float(x[col[g]]), float(sd[col[g]])) for g in free}
        if fix_first_scale and groups:
            self.kappa[groups[0]] = (1.0, 0.0)
        self.extra = x[n_nodes:n]
        k = len(self.rows)
        return x[:n_nodes], sd[:n_nodes], r[:k], w[:k]


def build(motion, readings, cfg, use_cable=True, revisits=(), use_centred_fallback=True, anchors=()):
    c_cfg = cfg["cable"]
    fps = motion["fps"]
    ints = motion["intervals"]
    nodes = sorted({it["k0"] for it in ints} | {it["k1"] for it in ints})
    g = Graph(nodes)
    idx = {k: i for i, k in enumerate(nodes)}
    for it in ints:
        dt = (it["k1"] - it["k0"]) / fps
        a, b = {idx[it["k1"]]: 1.0}, {idx[it["k0"]]: 1.0}
        if it["accepted"]:
            g.add(a, b, it["fit_dz"], max(it["sd"], c_cfg["vision_sigma_floor_m"]), "vision", it)
        elif (use_centred_fallback and it["reason"] and it["reason"].startswith("fit residual")
              and it["validity"] == "consistent" and np.isfinite(it["centred_sd"])
              and it["resid_px"] <= 2 * (cfg["motion"]["gate_px"] + cfg["motion"]["gate_rel"] * it["image_motion_px"])):
            sd = max(3 * it["centred_sd"], 0.25 * abs(it["centred"]) + 5e-4)
            g.add(a, b, it["centred"], sd, "vision_fallback", it)
        else:
            g.add(a, b, 0.0, c_cfg["gap_sigma_m_per_s"] * dt + 1e-3, "gap", it)
    tr = transitions(readings, fps) if (use_cable and readings) else []
    tr = [t for t in tr if nodes[0] < t[0] < nodes[-1]]
    prev = None
    for t in tr:
        b = g.new_var()
        plus = dict(g.at(t[0])); plus[b] = 1.0
        g.add(plus, {}, t[1], c_cfg["sigma_transition_m"], "cable", dict(t=t[0] / fps, value=t[1], var=b))
        if prev is not None:
            g.add({b: 1.0}, {prev[0]: 1.0}, 0.0, c_cfg["slack_step_m"], "slack", dict(t0=prev[1], t1=t[0] / fps))
        prev = (b, t[0] / fps)
    for rv in revisits:
        g.add(g.at(rv["frame_insertion"]), g.at(rv["frame_withdrawal"]), rv["dz"], rv["sd"], "revisit", rv)
    return g, tr


def stations_for_all_frames(g, x, sd, n_frames):
    f = np.arange(n_frames)
    return np.interp(f, g.nodes, x), np.interp(f, g.nodes, sd)


def run(motion, readings, cfg, revisits=(), log=print, anchors=()):
    n = len(motion["frames"])
    out = {}
    # passes for per-pass scale: before / after the turnaround (from the vision-only solution)
    variants = (("vision", False, (), None), ("vision_revisit", False, revisits, "fix"),
                ("fused", True, (), "free"), ("fused_revisit", True, revisits, "free"))
    turn = None
    for name, use_cable, rv, scale in variants:
        if use_cable and not readings:
            continue
        if "revisit" in name and not revisits:
            continue
        # anchors go into every variant except the pure-vision reference
        an = list(anchors) if name != "vision" else []
        g, tr = build(motion, readings, cfg, use_cable=use_cable, revisits=rv)
        groups = None
        if scale and turn is not None:
            groups = np.array([(0 if m["k0"] < turn else 1) if k in ("vision", "vision_fallback") else -1
                               for k, m in zip(g.kind, g.meta)])
            n0, n1 = (groups == 0).sum(), (groups == 1).sum()
            if min(n0, n1) < 0.2 * max(n0 + n1, 1):            # single pass (no real withdrawal): one scale
                groups = np.where(groups >= 0, 0, -1)
            elif an and not rv and not use_cable:
                groups = np.where(groups >= 0, 0, -1)          # without revisits or cable the pass ratio is unknown
        x, sd, r, w = g.solve(scale_groups=groups, fix_first_scale=(scale == "fix"))
        anchor_check = []
        if an and groups is not None:
            prior = {}
            for fa, fb, dist, asd in an:
                # vision rows fully inside [fa, fb]; all must belong to one pass for the anchor to define its kappa
                inside = [i for i, (k, m) in enumerate(zip(g.kind, g.meta))
                          if k in ("vision", "vision_fallback") and fa <= m["k0"] and m["k1"] <= fb]
                if not inside:
                    continue
                # the pass carrying most of the vision length between the two moments gets the prior
                length = {}
                for i in inside:
                    length[int(groups[i])] = length.get(int(groups[i]), 0.0) + g.rhs[i]
                gk = max(length, key=lambda q: abs(length[q]))
                kap = g.kappa.get(gk, (1.0, 0.0))[0]
                V = float(length[gk])                                       # raw vision length of that pass
                total = float(np.interp(fb, g.nodes, x) - np.interp(fa, g.nodes, x))
                G = total - kap * V                                         # length not carried by that scaled vision
                prior[gk] = ((dist - G) / V, asd / abs(V))
                anchor_check.append(dict(frame_a=fa, frame_b=fb, distance_m=dist, sd_m=asd, pass_group=gk,
                                         before_m=total, vision_part_m=kap * V, other_part_m=G))
            if prior:
                x, sd, r, w = g.solve(scale_groups=groups, fix_first_scale=False, kappa_prior=prior)
                for a_ in anchor_check:
                    a_["achieved_m"] = float(np.interp(a_["frame_b"], g.nodes, x) - np.interp(a_["frame_a"], g.nodes, x))
        if name == "vision":
            near = np.flatnonzero(x >= x.max() - 0.03)
            turn = 0.5 * (g.nodes[near[0]] + g.nodes[near[-1]])
        s_all, sd_all = stations_for_all_frames(g, x, sd, n)
        disagree = []
        for kind, meta, ri, wi in zip(g.kind, g.meta, r, w):
            if kind == "slack" and abs(ri) > 2.0:
                disagree.append(dict(kind="slack change", t0=meta["t0"], t1=meta["t1"],
                                     slack_change_m=float(ri * cfg["cable"]["slack_step_m"]), weight=float(wi)))
            if kind == "cable" and (wi < 0.35 or abs(ri) > 2.5):
                disagree.append(dict(kind="cable reading rejected", t0=meta["t"], t1=meta["t"], value=meta["value"],
                                     normalised_residual=float(ri), weight=float(wi)))
        out[name] = dict(station=s_all, anchors=anchor_check, sd=s_all * 0 + sd_all, nodes=g.nodes, node_station=x, node_sd=sd,
                         disagreements=disagree, transitions=tr, vision_scale=getattr(g, "kappa", {}),
                         slack=[(m["t"], float(g.extra[m["var"] - len(g.nodes)])) for k, m in zip(g.kind, g.meta) if k == "cable"],
                         rows=dict(vision=g.kind.count("vision"), vision_fallback=g.kind.count("vision_fallback"),
                                   gap=g.kind.count("gap"), cable=g.kind.count("cable"), revisit=g.kind.count("revisit"),
                                   anchor=len(anchor_check)))
        log(f"  {name}: span {np.ptp(s_all):.3f} m, max {s_all.max():.3f} m at {np.argmax(s_all) / motion['fps']:.1f} s, "
            f"end {s_all[-1]:+.3f} m, pass scales {{{', '.join(f'{k}: {v[0]:.3f}+-{v[1]:.3f}' for k, v in g.kappa.items())}}}, rows {out[name]['rows']}, "
            f"{len(disagree)} cable disagreement intervals")
    return out
