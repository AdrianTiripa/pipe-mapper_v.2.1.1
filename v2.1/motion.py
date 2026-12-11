"""Stage 2: camera motion along the tube from multi-frame tracks.

1. Keyframes are chosen from image motion: a new keyframe when the median track displacement since the last
   one exceeds motion.keyframe_px, when too few of its tracks survive, or after keyframe_max_frames. Slow
   creeping therefore accumulates baseline instead of being measured as many sub-pixel steps; fast pushes
   keep every frame.
2. Each keyframe interval is measured against the straight-cylinder model (tube.py): calibrated rays are
   intersected with a cylinder of the known radius, moved by (rotation, axial step dz, lateral step), and
   compared with the tracked rays in pixels. The camera's tilt and offset in the tube change slowly
   (centring attachment), so they are SHARED over a window of motion.window_s seconds instead of being
   re-estimated per pair, where they traded off against dz (v2.0.1 returned 0.78x the axial motion).
3. Acceptance is relative to the motion: median residual <= gate_px + gate_rel x median image motion.
   v2.0.1's fixed 2 px threshold rejected 78 % of pairs moving more than 4 mm.
4. Spatial support: tracks must cover min_quadrants clock quadrants. Hundreds of tracks on one patch do not
   constrain the pose.
5. Side-wall validity: each interval's axial step is also estimated separately from tracks in inner, middle
   and outer viewing-angle bands. On a cylinder they agree. A frontal surface (end cap, obstruction) seen at
   small angles makes the inner band report a much larger step. Disagreeing bands are dropped from the fit;
   if no consistent band remains the interval has no visual measurement and says why.
6. Every interval carries an axial standard deviation from the fit (Jacobian) plus a model floor.

Two estimates are exported per interval: the cylinder-model fit and the centred-camera median
(R/tan(theta) differences), which needs no pose and served as the scale cross-check in the diagnosis.
"""
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

import tube

VERSION = 4
BAND_NAMES = ("inner", "middle", "outer")


def choose_keyframes(tr, m_cfg):
    """Return list of (k0, k1, ids, xy0, xy1): keyframe intervals over non-duplicate frames."""
    order = sorted(tr["table"])
    intervals = []
    k0 = order[0]
    ids0, xy0 = tr["table"][k0]
    lookup0 = {int(i): j for j, i in enumerate(ids0)}
    n_since = 0
    for k in order[1:]:
        ids, xy = tr["table"][k]
        n_since += 1
        j0 = np.array([lookup0.get(int(i), -1) for i in ids])
        common = j0 >= 0
        disp = np.linalg.norm(xy[common] - xy0[j0[common]], axis=1) if common.any() else np.zeros(0)
        survival = common.sum() / max(1, len(ids0))
        med = float(np.median(disp)) if len(disp) else 0.0
        if med >= m_cfg["keyframe_px"] or survival < m_cfg["keyframe_survival"] or n_since >= m_cfg["keyframe_max_frames"] \
                or common.sum() < 3 * m_cfg["min_tracks"]:
            intervals.append((k0, k, xy0[j0[common]], xy[common], ids[common]))
            k0, ids0, xy0, n_since = k, ids, xy, 0
            lookup0 = {int(i): j for j, i in enumerate(ids0)}
    return intervals


def quadrant_counts(uv, cam):
    clock = tube.image_clock_deg(uv, cam)
    return np.bincount((clock // 90).astype(int) % 4, minlength=4)


def axis_frame(a):
    """Rotation whose rows are (x, y, axis): bearings @ M.T are expressed relative to the tube axis."""
    x = np.cross([0.0, 1.0, 0.0], a); x /= np.linalg.norm(x)
    return np.stack([x, np.cross(a, x), a])


def foe_axis(pairs, prior=np.array([0.0, 0.0, 1.0])):
    """Direction of translation (focus of expansion) from ray pairs: a . (b0 x b1) = 0 for pure translation.
    Robust (Cauchy) re-weighting. With the camera moving along the tube this is the tube axis in camera
    coordinates. Returns (axis, number of usable rays)."""
    N = []
    for b0, b1 in pairs:
        n = np.cross(b0, b1); s = np.linalg.norm(n, axis=1); ok = s > 2e-3
        N.append(n[ok] / s[ok, None])
    N = np.vstack(N) if N else np.zeros((0, 3))
    if len(N) < 30:
        return prior, len(N)
    w = np.ones(len(N))
    for _ in range(6):
        a = np.linalg.svd(N * w[:, None], full_matrices=False)[2][-1]
        a *= np.sign(a[2])
        w = 1 / (1 + ((N @ a) / 0.02) ** 2)
    return a, len(N)


def centred_dz(b0, b1, radius, axis=np.array([0.0, 0.0, 1.0])):
    M = axis_frame(axis)
    b0 = b0 @ M.T; b1 = b1 @ M.T
    t0 = np.arccos(np.clip(b0[:, 2], -1, 1)); t1 = np.arccos(np.clip(b1[:, 2], -1, 1))
    ok = (t0 > .03) & (t1 > .03)
    return radius / np.tan(t0[ok]) - radius / np.tan(t1[ok]), np.degrees(t0[ok]), ok


def band_test(b0, b1, radius, m_cfg, axis):
    """Axial step per viewing-angle band (angles about the tube axis, centred-camera median).

    Tracks outside motion.lens_valid_theta_deg are dropped first (the lens model under-reads motion in the
    image corners: see the diagnosis). The MIDDLE band is the side-wall reference. On a cylinder the inner
    band agrees with it; a frontal surface ahead (end cap, obstruction across the bore) makes the inner band
    over-read. Returns (band medians, keep mask, verdict)."""
    M = axis_frame(axis)
    th = np.degrees(np.arccos(np.clip((b0 @ M.T)[:, 2], -1, 1)))
    vlo, vhi = m_cfg["lens_valid_theta_deg"]
    keep = (th >= vlo) & (th <= vhi)
    d = np.full(len(b0), np.nan)
    dd, _, ok = centred_dz(b0, b1, radius, axis)
    d[np.flatnonzero(ok)] = dd
    lo, hi = m_cfg["band_split_deg"]
    bands = [keep & (th < lo), keep & (th >= lo) & (th < hi), keep & (th >= hi)]
    med = [float(np.nanmedian(d[b])) if np.isfinite(d[b]).sum() >= 8 else np.nan for b in bands]
    verdict = "consistent"
    ref = med[1]
    if np.isfinite(ref) and abs(ref) > 2e-4:
        for name, j in (("inner", 0), ("outer", 2)):
            v = med[j]
            if np.isfinite(v) and not (1 / m_cfg["band_ratio_max"] <= v / ref <= m_cfg["band_ratio_max"]):
                keep &= ~bands[j]
                verdict = (f"{name} band disagrees with the side wall (x{v / ref:.1f}): excluded" if verdict == "consistent"
                           else verdict + f"; {name} x{v / ref:.1f} excluded")
    return med, keep, verdict


def residual_fn(b0s, b1s, n_int, radius, f, m_cfg, prior):
    s_tilt, s_off = m_cfg["prior_tilt_rad"], m_cfg["prior_offset_frac"] * radius
    s_lat = 0.004

    def fun(x):
        st = x[:4]
        a = np.array([st[0], st[1], 1.0]); a /= np.linalg.norm(a)
        up, right = tube.cross_section_axes(a)
        o = np.array([st[2], st[3], 0.0])
        out = []
        for i in range(n_int):
            p = x[4 + 6 * i: 10 + 6 * i]
            _, P = tube.intersect(b0s[i], a, o, radius)
            Pn = (P - p[3] * a - p[4] * right - p[5] * up) @ tube.rotation(p[:3]).T
            pred = Pn / np.linalg.norm(Pn, axis=1, keepdims=True)
            out.append((f * (pred - b1s[i])).ravel())
            out.append(p[4:6] / s_lat)
        out.append(np.r_[(st[:2] - prior[:2]) / s_tilt, st[2:4] / s_off])
        return np.concatenate(out)
    return fun


def sparsity(sizes):
    n_int = len(sizes)
    rows = sum(3 * s + 2 for s in sizes) + 4
    J = lil_matrix((rows, 4 + 6 * n_int), dtype=int)
    r = 0
    for i, s in enumerate(sizes):
        J[r:r + 3 * s, :4] = 1
        J[r:r + 3 * s, 4 + 6 * i:10 + 6 * i] = 1
        r += 3 * s
        J[r:r + 2, 8 + 6 * i:10 + 6 * i] = 1
        r += 2
    J[r:r + 4, :4] = 1
    return J


def balanced_subset(uv, n, cam, rng):
    if len(uv) <= n:
        return np.arange(len(uv))
    clock = tube.image_clock_deg(uv, cam)
    sector = (clock // 30).astype(int)
    pick = []
    for s in rng.permutation(12):
        idx = np.flatnonzero(sector == s)
        pick.extend(rng.permutation(idx)[:max(1, n // 12)])
    return np.array(sorted(pick))[:n]


def solve_window(items, cam, radius, m_cfg, state, rng):
    """items: list of dicts with b0, b1 (rays). Returns pose, per-interval params, per-interval residual."""
    b0s, b1s = [], []
    for it in items:
        sub = balanced_subset(it["uv0"], 160, cam, rng)
        b0s.append(it["b0"][sub]); b1s.append(it["b1"][sub])
    n = len(items)
    x0 = np.zeros(4 + 6 * n)
    x0[:4] = state
    for i, it in enumerate(items):
        x0[7 + 6 * i] = it["centred"]
        if "rot0" in it:                                   # e.g. from an essential matrix (revisits)
            x0[4 + 6 * i:7 + 6 * i] = it["rot0"]
    t_max, o_max = m_cfg["max_tilt_rad"], m_cfg["max_offset_frac"] * radius
    lo = np.full_like(x0, -np.inf); hi = np.full_like(x0, np.inf)
    lo[:4] = [-t_max, -t_max, -o_max, -o_max]; hi[:4] = [t_max, t_max, o_max, o_max]
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    fun = residual_fn(b0s, b1s, n, radius, cam.f, m_cfg, state)
    sol = least_squares(fun, x0, jac_sparsity=sparsity([len(b) for b in b0s]), loss="cauchy", f_scale=1.0,
                        bounds=(lo, hi), x_scale=np.r_[.01, .01, .002, .002, np.tile([.003, .003, .003, .002, .001, .001], n)],
                        max_nfev=40, method="trf")
    x = sol.x
    # per-interval residuals and dz standard deviation (pose fixed; 6-parameter local Jacobian)
    out = []
    r_all = fun(x)
    pos = 0
    for i in range(n):
        s = len(b0s[i])
        e = np.linalg.norm(r_all[pos:pos + 3 * s].reshape(-1, 3), axis=1)
        pos += 3 * s + 2
        J = sol.jac[pos - 3 * s - 2:pos - 2, 4 + 6 * i:10 + 6 * i]
        J = J.toarray() if hasattr(J, "toarray") else np.asarray(J)
        try:
            cov = np.linalg.pinv(J.T @ J)
            scale2 = np.median(e) ** 2 / 0.4549 * 1.0            # robust variance of a 3-component residual
            sd = float(np.sqrt(max(cov[3, 3] * scale2 / 3, 0)))
        except np.linalg.LinAlgError:
            sd = np.inf
        out.append(dict(dz=float(x[7 + 6 * i]), rot=x[4 + 6 * i:7 + 6 * i].copy(), lateral=x[8 + 6 * i:10 + 6 * i].copy(),
                        resid_px=float(np.median(e)), sd_fit=sd))
    return x[:4].copy(), out


def solve(tr, cfg, log=print):
    m_cfg = cfg["motion"]
    cam = tube.FisheyeCamera(cfg["lens"]["params"])
    radius = cfg["pipe"]["diameter_cm"] / 200.0
    t0 = time.time()
    keys = choose_keyframes(tr, m_cfg)
    fps = tr["fps"]
    win = m_cfg["window_s"]
    rays = [(cam.bearings(xy0.astype(float)), cam.bearings(xy1.astype(float))) for _, _, xy0, xy1, _ in keys]
    by_win = {}
    for (k0, *_), r in zip(keys, rays):
        by_win.setdefault(int(k0 / fps // win), []).append(r)
    axes, prev = {}, np.array([0.0, 0.0, 1.0])
    for g in sorted(by_win):
        a, n_rays = foe_axis(by_win[g], prev)
        if np.degrees(np.arccos(np.clip(a[2], -1, 1))) > np.degrees(m_cfg["max_tilt_rad"]):
            a = prev                                          # implausible: keep the previous axis
        axes[g] = a; prev = a
    items = []
    for (k0, k1, xy0, xy1, ids), (b0, b1) in zip(keys, rays):
        axis = axes[int(k0 / fps // win)]
        disp = np.linalg.norm(xy1 - xy0, axis=1)
        med_band, keep, verdict = band_test(b0, b1, radius, m_cfg, axis)
        d_all, _, _ = centred_dz(b0[keep], b1[keep], radius, axis)
        q = quadrant_counts(xy0[keep], cam)
        item = dict(k0=k0, k1=k1, t0=k0 / fps, t1=k1 / fps, n=int(len(xy0)), n_used=int(keep.sum()),
                    image_motion_px=float(np.median(disp)) if len(disp) else 0.0, band_dz=med_band, validity=verdict,
                    quadrants=q.tolist(), centred=float(np.median(d_all)) if len(d_all) else 0.0,
                    centred_sd=float(1.4826 * np.median(np.abs(d_all - np.median(d_all))) / np.sqrt(max(len(d_all), 1)))
                    if len(d_all) else np.inf,
                    uv0=xy0[keep], b0=b0[keep], b1=b1[keep], ids=ids[keep], foe_axis=axis)
        reason = None
        if keep.sum() < m_cfg["min_tracks"]:
            reason = "too few tracks" + ("" if verdict == "consistent" else " after removing non-wall band")
        elif (q >= 5).sum() < m_cfg["min_quadrants"]:
            reason = f"tracks cover only {(q >= 5).sum()} clock quadrants"
        item["reason"] = reason
        items.append(item)
    log(f"  {len(items)} keyframe intervals from {len(tr['table'])} distinct frames ({time.time() - t0:.0f} s)")
    # windows
    rng = np.random.default_rng(0)
    usable = [i for i, it in enumerate(items) if it["reason"] is None]
    groups = {}
    for i in usable:
        groups.setdefault(int(items[i]["t0"] // win), []).append(i)
    poses = {}
    for g in sorted(groups):
        idx = groups[g]
        a = axes[g]
        prior = np.array([a[0] / a[2], a[1] / a[2], 0.0, 0.0])   # tilt prior centred on the measured FOE
        pose, res = solve_window([items[i] for i in idx], cam, radius, m_cfg, prior, rng)
        poses[g] = pose
        for i, r in zip(idx, res):
            it = items[i]
            it.update(fit_dz=r["dz"], rot=r["rot"], lateral=r["lateral"], resid_px=r["resid_px"], pose=pose,
                      sd_fit=r["sd_fit"])
            rel = m_cfg["gate_rel"] if it["validity"] == "consistent" else m_cfg["nonwall_gate_rel"]
            gate = m_cfg["gate_px"] + rel * it["image_motion_px"]
            if r["resid_px"] > gate:
                it["reason"] = (f"fit residual {r['resid_px']:.2f} px > gate {gate:.2f} px"
                                + ("" if it["validity"] == "consistent" else " (non-wall surface in view)"))
    for it in items:
        it["accepted"] = it["reason"] is None
        it.setdefault("fit_dz", np.nan); it.setdefault("resid_px", np.nan); it.setdefault("sd_fit", np.inf)
        it.setdefault("pose", np.full(4, np.nan))
        # model floor: 4 % of the step + 0.1 mm (lens / radius / cylinder imperfection), inflated when the
        # residual is large for the image motion (soft weighting instead of a hard threshold)
        rel = it["resid_px"] / max(it["image_motion_px"], 1.0) if np.isfinite(it["resid_px"]) else np.inf
        inflate = max(1.0, rel / m_cfg["typical_rel_residual"]) * (1.0 if it["validity"] == "consistent" else 2.0)
        it["sd"] = float(np.hypot(it["sd_fit"], 0.04 * abs(it["fit_dz"]) + 1e-4) * inflate) if it["accepted"] else np.inf
        for k in ("b0", "b1"):
            it.pop(k)
    acc = np.mean([it["accepted"] for it in items])
    log(f"  accepted {acc * 100:.1f} % of intervals; model fit vs centred median (accepted): "
        f"{np.nansum([it['fit_dz'] for it in items if it['accepted']]):.3f} m vs "
        f"{np.nansum([it['centred'] for it in items if it['accepted']]):.3f} m net; {time.time() - t0:.0f} s")
    return dict(intervals=items, fps=fps, frames=tr["frames"], duplicate=tr["duplicate"])
