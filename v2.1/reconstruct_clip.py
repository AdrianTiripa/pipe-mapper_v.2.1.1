"""Calibrated local COLMAP feature matching and reconstruction for the tube mapper."""
import json
import shutil
import sqlite3
import time
from contextlib import closing

import numpy as np
import pycolmap as pc

THREADS = 12
PAIR_ID_BASE = 2147483647

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def match_features(work, calibration, bridge=False, photometric=False):
    database = work / "features.db"
    reader = pc.ImageReaderOptions()
    reader.mask_path = work / "masks"
    model, params = calibration
    reader.camera_model = model
    reader.camera_params = ",".join(map(str, params))

    extraction = pc.FeatureExtractionOptions()
    extraction.num_threads = THREADS
    extraction.use_gpu = False
    extraction.sift.max_num_features = 8192 if photometric else 4096
    if bridge or photometric:
        # Preserve weaker texture in the darker pipe wall without changing the source pixels.
        extraction.sift.peak_threshold = .005
    pc.extract_features(database_path=database, image_path=work / "images",
                        camera_mode=pc.CameraMode.SINGLE, reader_options=reader,
                        extraction_options=extraction, device=pc.Device.cpu)

    matching = pc.FeatureMatchingOptions()
    matching.num_threads = THREADS
    matching.use_gpu = False
    matching.guided_matching = True
    pairing = pc.SequentialPairingOptions()
    pairing.overlap = 14 if bridge else 12
    pairing.quadratic_overlap = True
    pairing.loop_detection = False
    pairing.num_threads = THREADS
    pc.match_sequential(database_path=database, matching_options=matching,
                        pairing_options=pairing, device=pc.Device.cpu)

    # Reuse the descriptor matches; each reconstruction verifies their geometry again.
    with closing(sqlite3.connect(database)) as connection:
        names = dict(connection.execute("SELECT image_id, name FROM images"))
        pairs = [divmod(pair_id, PAIR_ID_BASE)
                 for (pair_id,) in connection.execute("SELECT pair_id FROM matches")]
    pair_list = work / "pair_list.txt"
    pair_list.write_text("".join(f"{names[a]} {names[b]}\n" for a, b in pairs), encoding="utf-8")
    return database, pair_list


def reconstruct(work, output, source_database, pair_list, calibration, max_runtime=-1,
                max_models=50, bridge=False, times=None):
    model_name, parameters = calibration
    label = "calibrated_" + model_name.lower()
    output = output / label
    output.mkdir()
    database = work / f"{label}.db"
    shutil.copy2(source_database, database)
    with closing(sqlite3.connect(database)) as connection, connection:
        width, height, native_model, native_params = connection.execute("SELECT width, height, model, params FROM cameras").fetchone()
        camera = pc.Camera(model=model_name, width=width, height=height, params=parameters)
        params_blob = np.asarray(camera.params, dtype=np.float64).tobytes()
        needs_verification = (native_model, native_params) != (int(camera.model.value), params_blob)
        if needs_verification:
            connection.execute("UPDATE cameras SET model=?, params=?, prior_focal_length=1",
                               (int(camera.model.value), params_blob))
            connection.execute("DELETE FROM two_view_geometries")
    if needs_verification:
        pc.verify_matches(database_path=database, pairs_path=pair_list,
                          options=pc.TwoViewGeometryOptions())

    options = pc.IncrementalPipelineOptions()
    options.num_threads = THREADS
    options.random_seed = 0
    options.min_model_size = 5
    options.max_num_models = max_models   # was 10: long videos hit that cap
    options.max_runtime_seconds = max_runtime   # -1 = no limit (long videos need far more than 150 s)
    # Down-pipe video is dominated by forward motion and can have little parallax.
    options.mapper.init_max_forward_motion = .999
    options.mapper.init_min_tri_angle = 6 if bridge else 8
    options.mapper.init_min_num_inliers = 80 if bridge else 100
    options.ba_refine_focal_length = False
    options.ba_refine_extra_params = False
    if bridge:
        options.mapper.abs_pose_min_inlier_ratio = .15
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_refine_extra_params = False

    start = time.monotonic()
    models = pc.incremental_mapping(database_path=database, image_path=work / "images",
                                    output_path=output / "sparse", options=options)
    rows = []
    for model_id, model in models.items():
        folder = output / "sparse" / str(model_id)
        folder.mkdir(parents=True, exist_ok=True)
        model.write(folder)
        model.export_PLY(folder / "points.ply")
        frames = sorted((times[im.name] for im in model.images.values() if im.has_pose and im.name in (times or {})))
        rows.append(dict(id=model_id, time_s=[frames[0], frames[-1]] if frames else None,
                         largest_registered_gap_s=round(max(np.diff(frames), default=0.0), 3), registered=int(model.num_reg_images()),
                         points=int(model.num_points3D()),
                         mean_reprojection_error_px=float(model.compute_mean_reprojection_error()),
                         mean_track_length=float(model.compute_mean_track_length())))
    write_json(output / "result.json", dict(
        label=label, profile="bridge" if bridge else "standard", camera_model=camera.model.name, camera_params=parameters,
        runtime_s=round(time.monotonic() - start, 2), models=rows,
        note=("Unscaled SfM; measured lens calibration, no imposed pipe shape." if calibration
              else "Unscaled SfM; fixed lens hypothesis, no imposed pipe shape."),
    ))
    return sum(row["points"] for row in rows)


