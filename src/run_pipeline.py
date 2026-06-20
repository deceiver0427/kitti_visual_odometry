import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import config
from src.dataset import list_image_files, load_calibration, load_poses, sequence_paths
from src.features import draw_matches
from src.match_stats import summarize_pair_stats
from src.matchers import build_matcher
from src.metrics import (
    absolute_translation_errors,
    relative_translation_errors,
    summarize_errors,
)
from src.plot_results import save_error_curve, save_trajectory_plot
from src.vo import estimate_relative_pose, ground_truth_scale, update_camera_pose


def load_gray(path):
    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Unable to read grayscale image: {image_path}")
    data = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read grayscale image: {image_path}")
    return image


def _write_image(path, image):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    extension = output.suffix if output.suffix else ".png"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise OSError(f"Unable to encode image for output: {output}")
    output.write_bytes(encoded.tobytes())


def _pose_stack_to_xyz(poses):
    return np.asarray([pose[:3, 3] for pose in poses], dtype=float)


def _metrics_dataframe(absolute_errors, relative_errors, frame_count, pair_stats):
    absolute_summary = summarize_errors(absolute_errors)
    relative_summary = summarize_errors(relative_errors)
    match_summary = summarize_pair_stats(pair_stats)
    rows = [
        ("absolute_mean_m", absolute_summary["mean"]),
        ("absolute_rmse_m", absolute_summary["rmse"]),
        ("absolute_max_m", absolute_summary["max"]),
        ("relative_mean_m", relative_summary["mean"]),
        ("relative_rmse_m", relative_summary["rmse"]),
        ("relative_max_m", relative_summary["max"]),
        ("frame_count", int(frame_count)),
    ]
    rows.extend((metric, value) for metric, value in match_summary.items())
    return pd.DataFrame(rows, columns=["metric", "value"])


def _dataframe_for_report(metrics_df):
    try:
        return metrics_df.to_markdown(index=False)
    except ImportError:
        return metrics_df.to_string(index=False)


def _feature_match_sample_status(generated):
    if generated:
        return "Feature match sample: generated"
    return (
        "Feature match sample: not generated "
        "(no successful pose-estimation pair was available)"
    )


def _write_report(sequence, frame_count, failed_pairs, metrics_df, output_path, feature_match_sample_generated):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    failed_lines = ["none"]
    if failed_pairs:
        failed_lines = [
            f"{previous_index}->{current_index}: {reason}"
            for previous_index, current_index, reason in failed_pairs
        ]
    report = "\n".join(
        [
            "# KITTI Visual Odometry Experiment Report",
            "",
            f"sequence: {sequence}",
            f"Frame count: {frame_count}",
            f"Failed frame pairs: {len(failed_pairs)}",
            "",
            "## Metrics",
            "",
            _dataframe_for_report(metrics_df),
            "",
            "## Outputs/Artifacts",
            "",
            "- outputs/figures/trajectory_comparison.png",
            "- outputs/figures/translation_error_curve.png",
            "- outputs/tables/metrics_summary.csv",
            "- outputs/reports/experiment_report.md",
            f"- outputs/figures/feature_matches_sample.png: {_feature_match_sample_status(feature_match_sample_generated)}",
            "",
            "## Failed Pairs",
            "",
            "\n".join(f"- {line}" for line in failed_lines),
            "",
        ]
    )
    output.write_text(report, encoding="utf-8")


def _save_feature_match_sample(previous_image, previous_keypoints, current_image, current_keypoints, matches):
    output = config.FIGURE_DIR / "feature_matches_sample.png"
    drawn = draw_matches(
        previous_image,
        previous_keypoints,
        current_image,
        current_keypoints,
        matches,
    )
    _write_image(output, drawn)


def run(sequence, data_root, max_frames, min_matches, camera=config.DEFAULT_CAMERA, matcher_name=config.DEFAULT_MATCHER):
    config.ensure_output_dirs()
    paths = sequence_paths(data_root, sequence, camera=camera)
    image_files = list_image_files(paths["image_dir"])
    camera_matrix = load_calibration(paths["calibration"], camera=camera)
    ground_truth_poses = load_poses(paths["poses"])
    matcher = build_matcher(matcher_name)

    available_frames = min(len(image_files), len(ground_truth_poses))
    frame_count = min(int(max_frames), available_frames) if max_frames is not None else available_frames
    if frame_count < 2:
        raise ValueError(f"Need at least 2 frames to run visual odometry, got {frame_count}")

    predicted_poses = [np.eye(4, dtype=float)]
    failed_pairs = []
    pair_stats = []
    saved_match_sample = False

    for frame_index in range(1, frame_count):
        previous_image = load_gray(image_files[frame_index - 1])
        current_image = load_gray(image_files[frame_index])
        match_result = matcher.match(previous_image, current_image)
        matches = match_result.matches

        if len(matches) < min_matches:
            predicted_poses.append(predicted_poses[-1].copy())
            failed_pairs.append((frame_index - 1, frame_index, f"{len(matches)} matches"))
            pair_stats.append({"good_matches": len(matches), "inliers": 0, "success": False})
            continue

        try:
            rotation, translation, pose_mask = estimate_relative_pose(
                match_result.points_prev,
                match_result.points_curr,
                camera_matrix,
                ransac_prob=config.RANSAC_PROB,
                ransac_threshold=config.RANSAC_THRESHOLD,
            )
        except RuntimeError as exc:
            predicted_poses.append(predicted_poses[-1].copy())
            failed_pairs.append((frame_index - 1, frame_index, str(exc)))
            pair_stats.append({"good_matches": len(matches), "inliers": 0, "success": False})
            continue

        scale = ground_truth_scale(ground_truth_poses[frame_index - 1], ground_truth_poses[frame_index])
        predicted_poses.append(update_camera_pose(predicted_poses[-1], rotation, translation, scale))
        pair_stats.append(
            {
                "good_matches": len(matches),
                "inliers": int(np.count_nonzero(pose_mask)) if pose_mask is not None else 0,
                "success": True,
            }
        )

        if not saved_match_sample:
            _save_feature_match_sample(
                previous_image,
                match_result.keypoints_prev,
                current_image,
                match_result.keypoints_curr,
                matches,
            )
            saved_match_sample = True

    predicted_xyz = _pose_stack_to_xyz(predicted_poses)
    ground_truth_xyz = _pose_stack_to_xyz(ground_truth_poses[:frame_count])
    absolute_errors = absolute_translation_errors(predicted_xyz, ground_truth_xyz)
    relative_errors = relative_translation_errors(predicted_xyz, ground_truth_xyz)
    metrics_df = _metrics_dataframe(absolute_errors, relative_errors, frame_count, pair_stats)

    save_trajectory_plot(
        predicted_xyz,
        ground_truth_xyz,
        config.FIGURE_DIR / "trajectory_comparison.png",
    )
    save_error_curve(
        absolute_errors,
        config.FIGURE_DIR / "translation_error_curve.png",
    )
    metrics_output = config.TABLE_DIR / "metrics_summary.csv"
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_output, index=False)
    _write_report(
        sequence,
        frame_count,
        failed_pairs,
        metrics_df,
        config.REPORT_DIR / "experiment_report.md",
        saved_match_sample,
    )
    return metrics_df


def build_parser():
    parser = argparse.ArgumentParser(description="Run the KITTI monocular visual odometry pipeline.")
    parser.add_argument("--sequence", default=config.DEFAULT_SEQUENCE, help="KITTI odometry sequence id.")
    parser.add_argument("--camera", default=config.DEFAULT_CAMERA, help="KITTI camera id: P0/P1 for gray, P2/P3 for color.")
    parser.add_argument(
        "--matcher",
        default=config.DEFAULT_MATCHER,
        choices=["orb", "lightglue", "superpoint-lightglue", "superpoint_lightglue"],
        help="Feature matcher to use.",
    )
    parser.add_argument("--max-frames", type=int, default=config.DEFAULT_MAX_FRAMES, help="Maximum frames to process.")
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT, help="KITTI odometry data root.")
    parser.add_argument("--min-matches", type=int, default=config.MIN_MATCH_COUNT, help="Minimum matches for pose estimation.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    metrics_df = run(
        sequence=args.sequence,
        camera=args.camera,
        data_root=args.data_root,
        max_frames=args.max_frames,
        min_matches=args.min_matches,
        matcher_name=args.matcher,
    )
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
