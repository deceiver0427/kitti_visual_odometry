import numpy as np
import pandas as pd
import pytest
import cv2


def test_load_gray_missing_file_raises_clear_error(tmp_path):
    from src.run_pipeline import load_gray

    missing = tmp_path / "missing.png"

    with pytest.raises(FileNotFoundError, match="Unable to read grayscale image"):
        load_gray(missing)


def test_load_gray_reads_image_from_unicode_path(tmp_path):
    from src.run_pipeline import load_gray

    image_dir = tmp_path / "中文路径"
    image_dir.mkdir()
    image_path = image_dir / "000000.png"
    image = np.full((4, 5), 127, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    image_path.write_bytes(encoded.tobytes())

    loaded = load_gray(image_path)

    assert loaded.shape == image.shape
    assert loaded.dtype == np.uint8
    assert int(loaded[0, 0]) == 127


def test_save_feature_match_sample_writes_to_unicode_output(monkeypatch, tmp_path):
    from src import run_pipeline

    output_dir = tmp_path / "中文输出"
    monkeypatch.setattr(run_pipeline.config, "FIGURE_DIR", output_dir)
    monkeypatch.setattr(
        run_pipeline,
        "draw_matches",
        lambda previous_image, previous_keypoints, current_image, current_keypoints, matches: np.zeros(
            (4, 5, 3), dtype=np.uint8
        ),
    )

    run_pipeline._save_feature_match_sample(
        np.zeros((4, 5), dtype=np.uint8),
        [],
        np.zeros((4, 5), dtype=np.uint8),
        [],
        [],
    )

    assert (output_dir / "feature_matches_sample.png").exists()


def test_run_writes_outputs_and_handles_insufficient_matches(monkeypatch, tmp_path):
    from src import run_pipeline
    from src.matchers import MatchResult

    def write_bytes_with_parent(output, content):
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)

    data_root = tmp_path / "data"
    image_files = [tmp_path / "000000.png", tmp_path / "000001.png"]
    gt_poses = np.stack([np.eye(4), np.eye(4)], axis=0)
    gt_poses[1, :3, 3] = np.array([1.0, 0.0, 0.0])

    monkeypatch.setattr(run_pipeline.config, "FIGURE_DIR", tmp_path / "figures")
    monkeypatch.setattr(run_pipeline.config, "TABLE_DIR", tmp_path / "tables")
    monkeypatch.setattr(run_pipeline.config, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(run_pipeline.config, "ensure_output_dirs", lambda: None)
    seen = {}

    def fake_sequence_paths(root, sequence, camera):
        seen["camera"] = camera
        return {
            "image_dir": tmp_path / "images",
            "calibration": tmp_path / "calib.txt",
            "poses": tmp_path / "00.txt",
        }

    def fake_load_calibration(path, camera):
        seen["calibration_camera"] = camera
        return np.eye(3)

    monkeypatch.setattr(run_pipeline, "sequence_paths", fake_sequence_paths)
    monkeypatch.setattr(run_pipeline, "list_image_files", lambda image_dir: image_files)
    monkeypatch.setattr(run_pipeline, "load_calibration", fake_load_calibration)
    monkeypatch.setattr(run_pipeline, "load_poses", lambda path: gt_poses)
    monkeypatch.setattr(run_pipeline, "load_gray", lambda path: np.zeros((8, 8), dtype=np.uint8))

    class EmptyMatcher:
        name = "fake"

        def match(self, previous_image, current_image):
            empty = np.empty((0, 2), dtype=np.float32)
            return MatchResult("fake", empty, empty.copy(), [], [], [])

    monkeypatch.setattr(run_pipeline, "build_matcher", lambda name: EmptyMatcher())
    monkeypatch.setattr(
        run_pipeline,
        "save_trajectory_plot",
        lambda predicted, ground_truth, output: write_bytes_with_parent(output, b"plot"),
    )
    monkeypatch.setattr(
        run_pipeline,
        "save_error_curve",
        lambda errors, output: write_bytes_with_parent(output, b"curve"),
    )

    metrics_df = run_pipeline.run(
        sequence="00",
        data_root=data_root,
        max_frames=2,
        min_matches=10,
        camera="P0",
        matcher_name="fake",
    )

    assert seen["camera"] == "P0"
    assert seen["calibration_camera"] == "P0"
    assert metrics_df["value"].notna().all()
    metrics = dict(zip(metrics_df["metric"], metrics_df["value"]))
    assert metrics["attempted_pairs"] == 1
    assert metrics["successful_pairs"] == 0
    assert metrics["failed_pairs"] == 1
    assert metrics["success_rate"] == 0.0
    assert metrics["mean_good_matches"] == 0.0
    assert metrics["mean_inliers"] == 0.0
    assert (tmp_path / "figures" / "trajectory_comparison.png").read_bytes() == b"plot"
    assert (tmp_path / "figures" / "translation_error_curve.png").read_bytes() == b"curve"
    assert (tmp_path / "tables" / "metrics_summary.csv").exists()
    report = (tmp_path / "reports" / "experiment_report.md").read_text(encoding="utf-8")
    assert "Failed frame pairs: 1" in report
    assert "sequence: 00" in report
    assert "## Metrics" in report
    assert "## Outputs/Artifacts" in report
    assert "outputs/figures/trajectory_comparison.png" in report
    assert "outputs/figures/translation_error_curve.png" in report
    assert "outputs/tables/metrics_summary.csv" in report
    assert "outputs/reports/experiment_report.md" in report
    assert "Feature match sample: not generated" in report
    assert "no successful pose-estimation pair was available" in report


def test_build_parser_defaults_and_help(capsys):
    from src import run_pipeline

    parser = run_pipeline.build_parser()
    args = parser.parse_args([])

    assert args.sequence == run_pipeline.config.DEFAULT_SEQUENCE
    assert args.max_frames == run_pipeline.config.DEFAULT_MAX_FRAMES
    assert args.data_root == run_pipeline.config.DATA_ROOT
    assert args.min_matches == run_pipeline.config.MIN_MATCH_COUNT
    assert args.camera == run_pipeline.config.DEFAULT_CAMERA
    assert args.matcher == run_pipeline.config.DEFAULT_MATCHER

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])

    assert exc_info.value.code == 0
    help_output = capsys.readouterr().out
    assert "--sequence" in help_output
    assert "--max-frames" in help_output
    assert "--data-root" in help_output
    assert "--min-matches" in help_output
    assert "--camera" in help_output
    assert "--matcher" in help_output


def test_write_report_marks_feature_match_sample_generated(tmp_path):
    from src import run_pipeline

    output = tmp_path / "reports" / "experiment_report.md"
    metrics_df = pd.DataFrame([("frame_count", 2)], columns=["metric", "value"])

    run_pipeline._write_report(
        sequence="00",
        frame_count=2,
        failed_pairs=[],
        metrics_df=metrics_df,
        output_path=output,
        feature_match_sample_generated=True,
    )

    report = output.read_text(encoding="utf-8")
    assert "## Outputs/Artifacts" in report
    assert "outputs/figures/feature_matches_sample.png: Feature match sample: generated" in report
