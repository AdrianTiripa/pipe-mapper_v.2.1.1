"""Camera + tube geometry for v1.5 tube odometry.

The model: the pipe is a straight cylinder of radius R. Over a short window (about 1 s) the camera's
pose INSIDE the tube is described by 4 numbers, in camera coordinates (x right, y down, z forward):
    tilt   (tx, ty): pipe axis direction a = normalise([tx, ty, 1])
    offset (ox, oy): the axis passes through o = (ox, oy, 0) metres (camera centre is the origin)
From one frame to the next the camera
    moves dz metres ALONG the pipe axis, and rotates by a small rotation vector w = (wx, wy, wz).

A tracked wall pixel in the earlier frame gives a viewing ray b. Where that ray meets the cylinder is the
3-D wall point P (the tube supplies the depth, no triangulation needed). Moving and rotating the camera
predicts where P appears in the next frame. The mismatch with the tracked position (in pixels) is
minimised over all tracks of all frame pairs in the window: that gives dz (metres!) for every pair.
The scale comes from R, so it does not drift: every frame is measured against the same radius.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


# ----------------------------------------------------------------------------- fisheye camera

class FisheyeCamera:
    """COLMAP OPENCV_FISHEYE: theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)."""

    def __init__(self, params):
        self.fx, self.fy, self.cx, self.cy = map(float, params[:4])
        self.k = np.array(params[4:8], float)
        self.f = .5 * (self.fx + self.fy)

    def distort(self, theta):
        t2 = theta * theta
        return theta * (1 + t2 * (self.k[0] + t2 * (self.k[1] + t2 * (self.k[2] + t2 * self.k[3]))))

    def undistort_theta(self, theta_d):
        theta = theta_d.copy()
        if not self.k.any():
            return theta
        for _ in range(12):                                   # Newton on distort(theta) = theta_d
            t2 = theta * theta
            f = self.distort(theta) - theta_d
            df = 1 + t2 * (3 * self.k[0] + t2 * (5 * self.k[1] + t2 * (7 * self.k[2] + t2 * 9 * self.k[3])))
            theta = theta - f / df
        return theta

    def bearings(self, uv):
        """Pixels (N,2) -> unit viewing rays (N,3) in camera coordinates."""
        x = (uv[:, 0] - self.cx) / self.fx
        y = (uv[:, 1] - self.cy) / self.fy
        theta = self.undistort_theta(np.hypot(x, y))
        phi = np.arctan2(y, x)
        s = np.sin(theta)
        return np.column_stack([s * np.cos(phi), s * np.sin(phi), np.cos(theta)])

    def project(self, P):
        """3-D points (N,3) in camera coordinates -> pixels (N,2) and off-axis angle theta (N,)."""
        r = np.hypot(P[:, 0], P[:, 1])
        theta = np.arctan2(r, P[:, 2])
        scale = self.distort(theta) / np.maximum(r, 1e-12)
        return np.column_stack([self.fx * scale * P[:, 0] + self.cx, self.fy * scale * P[:, 1] + self.cy]), theta

    def theta_map(self, width, height):
        """Off-axis angle (radians) of every pixel."""
        u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
        b = self.bearings(np.column_stack([u.ravel(), v.ravel()]))
        return np.arccos(np.clip(b[:, 2], -1, 1)).reshape(height, width)


def image_clock_deg(uv, cam):
    """Clock position of pixels as seen in the image (0 = 12 o'clock = image up, 90 = 3 o'clock = right)."""
    return np.degrees(np.arctan2(uv[:, 0] - cam.cx, -(uv[:, 1] - cam.cy))) % 360


# ----------------------------------------------------------------------------- tube geometry

def axis_and_offset(pose):
    tx, ty, ox, oy = pose
    a = np.array([tx, ty, 1.0])
    return a / np.linalg.norm(a), np.array([ox, oy, 0.0])


def rotation(w):
    """Rodrigues: rotation vector (3,) -> matrix (3,3)."""
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    k = w / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def intersect(b, a, o, radius):
    """Distance t along each ray b (N,3) from the camera to the cylinder (axis a through o, given radius).

    radius may be a scalar or an array broadcastable with t. The camera is inside the tube, so the
    larger root is the wall in front. Returns t (N,...) and the 3-D points t * b.
    """
    ba = b @ a
    bp = b - ba[..., None] * a                                # ray component perpendicular to the axis
    op = o - (o @ a) * a
    A = np.maximum(np.sum(bp * bp, axis=-1), 1e-12)
    B = bp @ op
    C = op @ op - np.asarray(radius) ** 2
    t = (B + np.sqrt(np.maximum(B * B - A * C, 0))) / A
    return t, t[..., None] * b


def cross_section_axes(a):
    """Unit 'up' and 'right' perpendicular to the axis: image up (-y) projected, right = a x up."""
    up = np.array([0.0, -1.0, 0.0]) - (-a[1]) * a
    up /= np.linalg.norm(up)
    return up, np.cross(a, up)


# ----------------------------------------------------------------------------- window solve

TILT_SCALE, OFFSET_SCALE = .05, .01                        # typical sizes: tilt rad, offset m
PAIR_SCALE = np.array([.005, .005, .005, .003])              # rotation rad, dz m


def pair_residuals(b0, b1, a, o0, o1, w, dz, radius, f):
    """Pixel-sized mismatch (3 per track) between predicted and tracked rays in the later frame.

    o0, o1: where the pipe axis passes, seen from the camera, in the earlier and the later frame. Their
    difference is the camera's SIDEWAYS motion (push-rod jerks); dz is the motion along the axis."""
    _, P = intersect(b0, a, o0, radius)
    lateral = o0 - o1
    lateral = lateral - (lateral @ a) * a
    Pn = (P - dz * a - lateral) @ rotation(w).T                # into the later camera frame
    pred = Pn / np.linalg.norm(Pn, axis=1, keepdims=True)
    return (f * (pred - b1)).ravel()


def initial_dz(b0, b1, radius):
    """Quick per-pair start value: camera on the axis, no rotation. Each track gives
    dz = R/tan(theta_before) - R/tan(theta_after); the median is robust to static features
    (lens dirt, illumination pattern) whose theta does not change."""
    t0 = np.arccos(np.clip(b0[:, 2], -1, 1)); t1 = np.arccos(np.clip(b1[:, 2], -1, 1))
    valid = (t0 > .01) & (t1 > .01)  # numerical guard only for the initial guess
    if not valid.any():
        return 0.0
    return float(np.median(radius / np.tan(t0[valid]) - radius / np.tan(t1[valid])))


def solve_pair(b0, b1, state, cfg_odo, radius, f):
    """One frame pair -> camera motion, carrying the camera's pose in the tube forward (a simple filter).

    state: [tx, ty, ox, oy] = tilt of the pipe axis and where the axis passes, seen from the camera in the
    EARLIER frame. Unknowns (10):
        corrections to the state (4)  - small random walk: prior pose_walk_tilt_rad / pose_walk_offset_m
        rotation w (3)                - free
        dz (1)                        - motion along the axis, free: this is the odometry
        sideways motion (2)           - prior smooth_lateral_m (push-rod jerks)
    plus a weak pull of the pose towards centred / aligned (prior_tilt_rad, prior_offset_frac).
    Two passes: tracks with error above max(3 px, 3 x median) are dropped after the first.
    Returns (state for the LATER frame, motion [wx, wy, wz, dz, lx, ly], median error px, tracks used)."""
    s_walk_t, s_walk_o = cfg_odo["pose_walk_tilt_rad"], cfg_odo["pose_walk_offset_m"]
    s_tilt, s_off = cfg_odo["prior_tilt_rad"], cfg_odo["prior_offset_frac"] * radius
    s_lat = cfg_odo["smooth_lateral_m"]

    def unpack(x):
        st = state + x[:4]
        a = np.array([st[0], st[1], 1.0]); a /= np.linalg.norm(a)
        up, right = cross_section_axes(a)
        o0 = np.array([st[2], st[3], 0.0])
        lateral = x[8] * right + x[9] * up                    # camera's sideways motion
        return st, a, o0, lateral

    def residuals(x, b0, b1):
        st, a, o0, lateral = unpack(x)
        _, P = intersect(b0, a, o0, radius)
        Pn = (P - x[7] * a - lateral) @ rotation(x[4:7]).T
        pred = Pn / np.linalg.norm(Pn, axis=1, keepdims=True)
        prior = np.r_[x[:2] / s_walk_t, x[2:4] / s_walk_o, x[8:10] / s_lat,
                      st[:2] / s_tilt, st[2:4] / s_off]
        return np.concatenate([(f * (pred - b1)).ravel(), prior])

    # HARD limits on the pose (a real camera stays inside the pipe and roughly aligned with it): without
    # them the pose ran away on the test video (tilt -> 90 deg, offset > radius) and dz became meaningless.
    t_max, o_max = cfg_odo["max_tilt_rad"], cfg_odo["max_offset_frac"] * radius
    state = np.clip(state, [-t_max, -t_max, -o_max, -o_max], [t_max, t_max, o_max, o_max])
    lo = np.r_[[-t_max, -t_max, -o_max, -o_max] - state, [-np.inf] * 6]
    hi = np.r_[[t_max, t_max, o_max, o_max] - state, [np.inf] * 6]
    lo[:4] -= 1e-9; hi[:4] += 1e-9
    x = np.zeros(10)
    x[7] = initial_dz(b0, b1, radius)
    # When the camera hardly moves, its pose in the tube is not observable (no parallax): freeze it,
    # otherwise it wanders during stops and produces fake motion (seen at 50-60 s of the test video).
    if abs(x[7]) < cfg_odo["freeze_below_m"]:
        lo[:4], hi[:4] = -1e-9, 1e-9
    scale = np.array([.01, .01, .002, .002, .005, .005, .005, .003, .002, .002])
    used = len(b0)
    for _ in range(2):
        x = least_squares(residuals, np.clip(x, lo + 1e-12, hi - 1e-12), args=(b0, b1), loss="cauchy", f_scale=1.0,
                          x_scale=scale, bounds=(lo, hi), max_nfev=int(cfg_odo["max_nfev"]), method="trf").x
        e = np.linalg.norm(residuals(x, b0, b1)[:3 * len(b0)].reshape(-1, 3), axis=1)
        keep = e < max(3.0, 3 * np.median(e))
        if keep.sum() >= 10 and not keep.all():
            b0, b1 = b0[keep], b1[keep]
        used = len(b0)
    e = np.linalg.norm(residuals(x, b0, b1)[:3 * len(b0)].reshape(-1, 3), axis=1)
    st, a, o0, lateral = unpack(x)
    o1 = o0 - lateral                                         # the axis, seen from the later camera position
    # rotate the pose into the later camera frame (the camera turned by w)
    Rw = rotation(x[4:7])
    a1 = Rw @ a; a1 /= a1[2]
    o1 = Rw @ o1
    o1 -= o1[2] / a1[2] * a1                                  # re-express where the axis crosses z = 0
    new_state = np.clip([a1[0], a1[1], o1[0], o1[1]], [-t_max, -t_max, -o_max, -o_max], [t_max, t_max, o_max, o_max])
    return new_state, np.r_[x[4:8], x[8:10]], float(np.median(e)), used, st


# ----------------------------------------------------------------------------- local shape (kappa)

def shape_of_tracks(b0, b1, state, motion, radius, f, kappa_range, max_error_px, n_kappa=49):
    """For each track: the distance from the pipe axis (as a fraction kappa of the radius) that best explains
    its motion between the two frames. kappa = 1: on the wall. < 1: closer (object, root, deposit, dent).
    > 1: farther (opening, lateral, joint gap). state: pose in the EARLIER frame (as used by solve_pair);
    motion: [wx, wy, wz, dz, lx, ly]. Also returns each point's distance ahead of the camera along the
    axis and its clock position. Tracks without a clear best fit are dropped."""
    a = np.array([state[0], state[1], 1.0]); a /= np.linalg.norm(a)
    up, right = cross_section_axes(a)
    o0 = np.array([state[2], state[3], 0.0])
    lateral = motion[4] * right + motion[5] * up
    kappas = np.linspace(kappa_range[0], kappa_range[1], n_kappa)
    _, P = intersect(b0[:, None, :], a, o0, kappas[None, :] * radius)            # (N, K, 3)
    Pn = (P - motion[3] * a - lateral) @ rotation(motion[:3]).T
    pred = Pn / np.linalg.norm(Pn, axis=2, keepdims=True)
    err = f * np.linalg.norm(pred - b1[:, None, :], axis=2)                       # (N, K)
    best = np.argmin(err, axis=1)
    ok = (err[np.arange(len(best)), best] < max_error_px) & (best > 0) & (best < n_kappa - 1)
    Pb = P[np.arange(len(best)), best]
    ahead = Pb @ a                                                                 # along the axis, from the camera
    rel = Pb - o0
    rel -= (rel @ a)[:, None] * a
    clock = np.degrees(np.arctan2(rel @ right, rel @ up)) % 360
    return kappas[best][ok], ahead[ok], clock[ok]
