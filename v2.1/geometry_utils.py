"""Circle fits and the pipe frame of a local COLMAP model (from v1.0: pipe_bundle_adjust.robust_circle and
pipe_mapper.geometry), copied here so v1.5 does not depend on the v1.0 scripts."""
import numpy as np


def circle_fit(xy):
    """Algebraic circle fit (x^2+y^2 = 2cx x + 2cy y + k). Returns centre, radius or None."""
    A = np.column_stack([2 * xy, np.ones(len(xy))])
    sol, *_ = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)
    r2 = sol[2] + sol[:2] @ sol[:2]
    return (sol[:2], np.sqrt(r2)) if r2 > 0 else None


def robust_circle(xy, rng, trials=200, tol=.06):
    """RANSAC circle: best 3-point circle by inliers within tol x radius, refitted on its inliers."""
    if len(xy) < 30:
        return None
    best = None
    for _ in range(trials):
        f = circle_fit(xy[rng.choice(len(xy), 3, replace=False)])
        if f is None:
            continue
        inl = np.abs(np.linalg.norm(xy - f[0], axis=1) - f[1]) <= tol * f[1]
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 20:
        return None
    return circle_fit(xy[best])


def geometry(P, C, down):
    """Pipe frame of a model: axis = main direction of the camera centres C (first -> last), up = opposite of
    the median camera 'down'. Returns mean, basis B (rows: axis, up, right), median circle centre (up, right)
    and median radius, both in model units, from 16 slices along the axis."""
    mean = C.mean(0)
    axis = np.linalg.svd(C - mean, full_matrices=False)[2][0]
    if (C[-1] - C[0]) @ axis < 0:
        axis = -axis
    up = -np.median(down, axis=0)
    up -= axis * (up @ axis)
    up /= max(np.linalg.norm(up), 1e-12)
    right = np.cross(axis, up)
    B = np.stack([axis, up, right])
    q = (P - mean) @ B.T
    lo, hi = np.percentile(q[:, 0], [3, 97])
    fits = []
    for k, x in enumerate(np.linspace(lo, hi, 16)):
        sel = abs(q[:, 0] - x) < max((hi - lo) / 24, 1e-6)
        f = robust_circle(q[sel, 1:], np.random.default_rng(k), trials=80) if sel.sum() >= 30 else None
        if f:
            fits.append(f)
    if not fits:
        raise ValueError("No cross-section fit; cannot assign a scale.")
    return mean, B, np.median([f[0] for f in fits], axis=0), float(np.median([f[1] for f in fits]))
