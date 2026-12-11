"""Run Pipe Mapper v2.1 on an L09D2 tube recording. Place beside the existing L09D2 OCR read_cable.py.

    python run_v21.py VIDEO              cable + vision (cable readings are cached by read_cable.py)
    python run_v21.py VIDEO --no-cable   vision only (+ revisits)
    python run_v21.py VIDEO --no-local   skip COLMAP (fast re-run)
Existing v2.0.1 results in runs/<video>/v2.0.1* are overlaid in the viewer as baselines.
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video", type=Path)
ap.add_argument("--no-cable", action="store_true")
ap.add_argument("--no-local", action="store_true")
ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
ap.add_argument("--work", type=Path)
ap.add_argument("--no-anchors", action="store_true", help="ignore v2.1/recordings/<video>.toml")
ap.add_argument("--contact", nargs=2, type=float, metavar=("SECONDS", "METRES"),
                help="time of contact from video start and measured lens travel from frame zero")
args = ap.parse_args()
if args.contact and not all(math.isfinite(v) and v > 0 for v in args.contact):
    ap.error("--contact requires positive finite seconds and metres")
video = args.video.resolve(strict=True)
out = args.work or root / "runs" / video.stem / ("v2.1" if args.no_cable else "v2.1_cable")
cmd = [sys.executable, str(root / "v2.1" / "run.py"), "--video", str(video), "--output", str(out),
       "--config", str(root / "v2.1" / "config" / "l09d2_tube.toml")]
if not args.no_cable:
    try:
        from read_cable import cached_readings
    except ImportError as exc:
        ap.error(f"Place run_v21.py beside the L09D2 OCR read_cable.py ({exc}), or use --no-cable.")
    cmd += ["--cable-readings", str(cached_readings(video))]
for b in sorted((root / "runs" / video.stem).glob("v2.0.1*/odometry.csv")):
    cmd += ["--baseline", str(b)]
if args.no_local:
    cmd.append("--no-local")
rec = root / "v2.1" / "recordings" / (video.stem + ".toml")     # per-recording facts ([anchors]), if present
if rec.is_file() and not args.no_anchors:
    cmd += ["--recording", str(rec)]
# Explicit command input takes precedence over older per-video contact settings.
cmd += ["--set", f"anchors.contact={args.contact or []}"]
for s in args.set:
    cmd += ["--set", s]
subprocess.run(cmd, check=True)
print("Viewer:", out / "viewer.html")
