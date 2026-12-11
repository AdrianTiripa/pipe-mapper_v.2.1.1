# Pipe Mapper v2.1.1

Offline software that takes a video from a push camera inside a straight pipe and estimates:

- where the camera was along the pipe at each moment (the *station*, in metres from the first frame);
- an unrolled image of the pipe wall in station × clock-position coordinates;
- a ranked list of *findings*: wall regions that look different from the wall around them, with the source frames that show each one.

This repository contains the v2.1.1 code and the results for one test recording (`Test_1`) made in a 2.57 m cardboard tube with a 7.5 cm inner diameter. It is part of an ECE 498 senior thesis at Princeton University (interim report, December 2026).

## Repository contents

| Path | What it is |
|---|---|
| `run_v21.py` | Main entry point. Runs the full pipeline on one video. |
| `rank_findings.py` | Adds the ranked review panel to a finished run's viewer. |
| `read_cable.py`, `l09d2_digits.npz` | Reads the cable counter that the camera's monitor writes on each frame. |
| `calibrate_camera.py`, `calibration.json` | Lens calibration from a checkerboard video, and the result used here. |
| `v2.1/` | The pipeline: tracking, travel estimation, revisits, station fusion, findings, local 3D, viewer. `v2.1/README.md` has the detailed development notes. |
| `v2.1/config/l09d2_tube.toml` | Camera and tube settings (lens parameters, 7.5 cm diameter, overlay boxes). |
| `results/test_1/` | The two ranked viewers for Test_1, with and without the cable readings. |
| `data/test_1/marker_survey.csv` | Tape-measured marker positions for Test_1 and the matches chosen during review. |

## Viewing the Test_1 results (no installation needed)

Open `results/test_1/viewer_with_cable.html` or `viewer_without_cable.html` in a browser. The viewer shows the camera station over time, the unrolled wall, a 3D view and the ranked findings. To see the source frame for a finding, load the video `Test_1.mkv` with the file chooser in the page. The video is read locally; nothing is uploaded.

The Test_1 video is too large for the repository. It is available as a download in the Releases section of this repository. Place it at `data/test_1/Test_1.mkv`.

## Running the pipeline

Requirements: Python 3.11 or newer.

```bash
pip install -r v2.1/requirements.txt
```

Run on Test_1. `--contact 78 2.50` gives the one known distance used in the report: the lens travelled 2.50 m from the first frame to touching the end cap at 78 s.

```bash
# with cable readings (output: runs/Test_1/v2.1_cable/)
python run_v21.py data/test_1/Test_1.mkv --contact 78 2.50
python rank_findings.py data/test_1/Test_1.mkv

# video only, without cable readings (output: runs/Test_1/v2.1/)
python run_v21.py data/test_1/Test_1.mkv --no-cable --contact 78 2.50
python rank_findings.py data/test_1/Test_1.mkv --work runs/Test_1/v2.1
```

Each run writes `viewer.html`. `rank_findings.py` adds `viewer_rank_findings.html` in the same folder. The first run takes several minutes; later runs reuse unchanged stages from the cache.

Other options: `--no-local` skips the local 3D reconstructions (faster); `--set SECTION.KEY=VALUE` changes a setting from `v2.1/defaults.toml`.

## Limitations

- The settings were developed on recordings from the same tube and camera. They have not yet been tested on a new recording with the software frozen.
- The pipeline assumes a straight pipe and a calibrated camera. It did not transfer to an uncalibrated camera in a real sewer pipe.
- Clock positions are relative to the image. Camera roll is not measured.
- Findings are wall regions that look unusual. They are not classified, and the list contains seams, glare and repeated views of the end cap.

## Use of AI tools

The code was written with AI coding assistants (OpenAI ChatGPT and Anthropic Claude). The research direction, the experiments, the data collection, the evaluation and the design decisions were the author's.

## Author

Adrian Tiripa, Department of Electrical and Computer Engineering, Princeton University. Adviser: Prof. Jaime Fernández Fisac.
