"""Fit the L09D2 lens from a 9 x 6 inner-corner checkerboard video."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="+")
    parser.add_argument("--square-mm", type=float, default=19.9)
    parser.add_argument("--output", type=Path, default=Path("calibration.json"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    corners, frames = [], []
    size = None
    for video in args.video:
        capture = cv2.VideoCapture(video)
        width, height, count = (int(capture.get(k)) for k in
                                (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise SystemExit("Cannot open the video or read its frame rate.")
        if size and size != (width, height):
            raise ValueError("Input resolutions differ")
        size = (width, height)
        for i in range(round(fps / 2), count, max(1, round(2 * fps))):
            capture.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = capture.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            ok, points = cv2.findChessboardCornersSB(small, (9, 6))
            if not ok:
                continue
            points = (points + 0.5) * [width / small.shape[1], height / small.shape[0]] - 0.5
            points = cv2.cornerSubPix(gray, points.astype(np.float32), (5, 5), (-1, -1),
                                      (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            points = points.reshape(-1, 1, 2)
            if points[0, 0, 0] > points[-1, 0, 0]:
                points = points[::-1].copy()
            if any(np.linalg.norm(points - previous, axis=2).mean() < width * 0.019 for previous in corners):
                continue
            corners.append(points.astype(float))
            frames.append([Path(video).name, i])
        capture.release()
    if len(frames) < 10:
        raise SystemExit("Fewer than ten distinct views detected.")
    board = np.zeros((54, 1, 3))
    board[:, 0, :2] = np.mgrid[:9, :6].T.reshape(-1, 2) * args.square_mm
    def solve(indices):
        return cv2.fisheye.calibrate([board] * len(indices), [corners[i] for i in indices],
                                     (width, height), None, None,
                                     flags=cv2.fisheye.CALIB_FIX_K3 | cv2.fisheye.CALIB_FIX_K4 | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC)
    def fit(indices):
        indices = list(indices)
        _, K, D, rotations, translations = solve(indices)
        residuals = []
        for index, r, t in zip(indices, rotations, translations):
            pred, _ = cv2.fisheye.projectPoints(board, r, t, K, D)
            residuals.append(np.sqrt(np.mean(np.sum((pred - corners[index])**2, axis=2))))
        median = np.median(residuals)
        mad = np.median(np.abs(residuals - median))
        keep = [i for i, err in zip(indices, residuals) if err <= median + max(0.5, 3 * 1.4826 * mad)]
        return solve(keep), keep
    held = list(range(2, len(frames), 5))
    (_, K, D, _, _), _ = fit([i for i in range(len(frames)) if i not in held])
    errors = []
    for i in held:
        uv = cv2.fisheye.undistortPoints(corners[i], K, D)
        ok, r, t = cv2.solvePnP(board, uv, np.eye(3), None)
        if not ok:
            raise RuntimeError("Cannot estimate validation board pose")
        prediction, _ = cv2.fisheye.projectPoints(board, r, t, K, D)
        errors.append(float(np.sqrt(np.mean(np.sum((prediction - corners[i])**2, axis=2)))))
    (rms, K, D, _, _), kept = fit(range(len(frames)))
    data = dict(model="OPENCV_FISHEYE", width=width, height=height,
                params=[K[0,0], K[1,1], K[0,2], K[1,2], *D.ravel()],
                square_mm=args.square_mm, inner_corners=[9,6], frames=[frames[i] for i in kept],
                rms_px=rms, held_out_frames=[frames[i] for i in held], held_out_rms_px=errors)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(data["params"], rms, np.median(errors), len(kept))
if __name__ == "__main__":
    main()
