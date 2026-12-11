"""Shared helpers for Pipe Mapper v2.1: configuration, stage caching, small geometry utilities."""
import copy
import hashlib
import json
import pickle
import tempfile
import time
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:          # Python 3.10
    import tomli as tomllib

import numpy as np

HERE = Path(__file__).resolve().parent
VERSION = "2.1.1"


# ----------------------------------------------------------------------------- configuration

def read_toml(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def merge(base, extra, where=""):
    """Write extra over base. A key missing from base is an error (typos must not pass silently)."""
    out = copy.deepcopy(base)
    for key, value in extra.items():
        name = f"{where}.{key}" if where else key
        if key not in base:
            raise ValueError(f"Unknown config key '{name}'. Check defaults.toml.")
        if isinstance(base[key], dict):
            out[key] = merge(base[key], value, name)
        else:
            out[key] = value
    return out


def parse_override(text):
    if "=" not in text:
        raise ValueError(f"--set needs section.key=value, got '{text}'")
    path, value = text.split("=", 1)
    parts = path.strip().split(".")
    parsed = tomllib.loads(f"v = {value.strip()}")["v"]
    out = node = {}
    for p in parts[:-1]:
        node[p] = {}
        node = node[p]
    node[parts[-1]] = parsed
    return out


def load_config(profile, overrides=(), recording=None):
    cfg = read_toml(HERE / "defaults.toml")
    cfg = merge(cfg, read_toml(profile))
    if recording is not None:                 # facts about one recording (not the camera); only [anchors]
        extra = read_toml(recording)
        if set(extra) - {"anchors"}:
            raise ValueError(f"{recording}: a recording file may only contain [anchors]")
        cfg = merge(cfg, extra)
    for text in overrides:
        cfg = merge(cfg, parse_override(text))
    if cfg["pipe"]["diameter_cm"] <= 0 or len(cfg["lens"]["params"]) != 8:
        raise ValueError("The profile must give pipe.diameter_cm and eight OPENCV_FISHEYE lens.params.")
    return cfg


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def key_of(*parts):
    """Stable fingerprint of a stage's inputs (upstream keys, config sections, code versions)."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def cached(cache_dir, name, key, compute, log, force=False):
    """Run compute() unless cache_dir/name.pkl holds a result with the same key. Returns (value, seconds)."""
    path = Path(cache_dir) / f"{name}.pkl"
    if path.is_file() and not force:
        with open(path, "rb") as f:
            stored = pickle.load(f)
        if stored.get("key") == key:
            log(f"[{name}] reused from cache")
            return stored["value"], 0.0
    log(f"[{name}] computing ...")
    t0 = time.time()
    value = compute()
    with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as f:
        tmp = Path(f.name)
        pickle.dump(dict(key=key, value=value), f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return value, time.time() - t0


def to_jsonable(v):
    if isinstance(v, dict):
        return {str(k): to_jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return to_jsonable(v.tolist())
    return v


def overlay_mask(height, width, boxes, scale=1.0, margin=3):
    """True where pixels are usable (not an overlay box, not the outer border)."""
    m = np.ones((height, width), bool)
    m[:4] = m[-4:] = False
    m[:, :4] = m[:, -4:] = False
    for left, top, right, bottom in boxes:
        m[max(0, int(top * scale) - margin):int(bottom * scale) + margin,
          max(0, int(left * scale) - margin):int(right * scale) + margin] = False
    return m
