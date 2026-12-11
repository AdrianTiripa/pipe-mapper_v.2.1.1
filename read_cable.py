"""Extract the native L09D2 green payout overlay once per source video."""
import argparse
import csv
import hashlib
import os
import re
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CROP = (1320, 180, 1730, 270)
TEMPLATES = ROOT / "l09d2_digits.npz"


def green(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    return (g - r > 60) & (g - b > 60)


def tight(mask):
    y, x = np.where(mask)
    return mask[y.min():y.max()+1, x.min():x.max()+1]


def normalize(mask):
    mask = tight(mask)
    h, w = mask.shape
    return mask[np.arange(40)[:, None] * h // 40, np.arange(24) * w // 24]


def read_overlay(rgb, templates):
    mask = green(rgb)
    edges = np.flatnonzero(np.diff(np.r_[False, mask.any(axis=0), False]))
    symbols = []
    scores = []
    for left, right in edges.reshape(-1, 2):
        region = mask[:, left:right]
        glyph = tight(region)
        h, w = glyph.shape
        if glyph.sum() < 4:
            continue
        if 3 <= h <= 13 and 3 <= w <= 13 and np.where(region)[0].min() >= 50:
            symbols.append(".")
        elif 2 <= h <= 12 and 12 <= w <= 32:
            symbols.append("-")
        elif 33 <= h <= 55 and 10 <= w <= 40:
            image = normalize(glyph)
            union = (templates | image).sum(axis=(1, 2))
            similarity = (templates & image).sum(axis=(1, 2)) / union
            best = int(similarity.argmax())
            score = similarity[best]
            if score < 0.70 or score - np.partition(similarity, -2)[-2] < 0.035:
                return "", "", "ambiguous"
            scores.append(score)
            symbols.append("0123456789M"[best])
        else:
            return "", "", "unexpected_shape"
    token = "".join(symbols)
    if not re.fullmatch(r"-?\d{1,3}\.\dM", token):
        return "", "", "unreadable"
    return token[:-1], round(min(scores), 3), "read"


def cached_readings(video):
    import cv2

    digest = hashlib.sha256()
    with video.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    for dependency in (Path(__file__), TEMPLATES):
        digest.update(dependency.read_bytes())
    folder = ROOT / "runs" / video.stem / "ocr" / digest.hexdigest()[:20]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "cable_readings.csv"
    if target.is_file():
        print("Using saved cable readings:", target, flush=True)
        return target
    with np.load(TEMPLATES, allow_pickle=False) as data:
        templates = data["glyphs"]
    cap = cv2.VideoCapture(str(video))
    tmp = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        size = tuple(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if size != (1920, 1080) or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Expected native 1920x1080 L09D2 video with a valid frame rate. Got {size}, {fps} fps.")
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, round(fps / 5))
        tested = good = frame = 0
        previous = None
        x0, y0, x1, y1 = CROP
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                         dir=folder, delete=False) as stream:
            tmp = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(["image_name", "time_s", "cable_m", "delta_cable_m", "glyph_similarity", "status"])
            while cap.grab():
                if frame % stride == 0:
                    ok, image = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Cannot decode frame {frame}")
                    value, score, status = read_overlay(image[y0:y1, x0:x1, ::-1], templates)
                    current = float(value) if value else None
                    delta = "" if current is None or previous is None else round(current - previous, 1)
                    writer.writerow([f"f_{frame:06d}.jpg", round(frame / fps, 4), value, delta, score, status])
                    previous = current
                    good += status == "read"
                    tested += 1
                frame += 1
        if expected > 0 and frame + 1 < expected:
            raise ValueError(f"Decode ended at frame {frame} of {expected}.")
        print(f"Cable readings accepted: {good}/{tested} sampled frames", flush=True)
        if not good:
            raise ValueError("No readable cable overlay. Inspect the input or use --no-cable for vision only.")
        os.replace(tmp, target)
    finally:
        cap.release()
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print("Cable readings:", target, flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    cached_readings(parser.parse_args().video.resolve(strict=True))
