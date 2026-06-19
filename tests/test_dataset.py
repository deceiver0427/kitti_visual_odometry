from pathlib import Path

import numpy as np
import pytest

from src.dataset import load_calibration, load_poses, list_image_files, sequence_paths


def test_load_calibration_reads_projection_matrix(tmp_path):
    calib = tmp_path / "calib.txt"
    calib.write_text(
        "P0: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        "P1: 1 0 0 0 0 1 0 0 0 0 1 0\n"
        "P2: 7.1e+02 0 6.0e+02 0 0 7.1e+02 1.8e+02 0 0 0 1 0\n",
        encoding="utf-8",
    )
    matrix = load_calibration(calib, camera="P2")
    expected_matrix = np.array(
        [
            [710.0, 0.0, 600.0],
            [0.0, 710.0, 180.0],
            [0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(matrix, expected_matrix)


def test_load_poses_reads_xyz_translation(tmp_path):
    pose_file = tmp_path / "00.txt"
    pose_file.write_text(
        "1 0 0 0 0 1 0 0 0 0 1 0\n"
        "1 0 0 1 0 1 0 2 0 0 1 3\n",
        encoding="utf-8",
    )
    poses = load_poses(pose_file)
    expected_first = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    expected_second = np.array(
        [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(poses[0], expected_first)
    np.testing.assert_allclose(poses[1], expected_second)


def test_list_image_files_sorts_pngs(tmp_path):
    image_dir = tmp_path / "image_2"
    image_dir.mkdir()
    (image_dir / "000002.png").write_bytes(b"2")
    (image_dir / "000001.png").write_bytes(b"1")
    files = list_image_files(image_dir)
    assert [Path(path).name for path in files] == ["000001.png", "000002.png"]


def test_sequence_paths_uses_camera_image_directory(tmp_path):
    paths = sequence_paths(tmp_path, "00", camera="P0")

    assert paths["sequence_dir"] == tmp_path / "sequences" / "00"
    assert paths["image_dir"] == tmp_path / "sequences" / "00" / "image_0"
    assert paths["calibration"] == tmp_path / "sequences" / "00" / "calib.txt"
    assert paths["poses"] == tmp_path / "poses" / "00.txt"


def test_list_image_files_missing_directory_raises(tmp_path):
    image_dir = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="Image directory not found"):
        list_image_files(image_dir)


def test_list_image_files_file_path_raises_not_directory(tmp_path):
    image_path = tmp_path / "000001.png"
    image_path.write_bytes(b"1")

    with pytest.raises(NotADirectoryError, match="Image path is not a directory"):
        list_image_files(image_path)


def test_load_poses_skips_empty_lines(tmp_path):
    pose_file = tmp_path / "00.txt"
    pose_file.write_text(
        "\n"
        "1 0 0 0 0 1 0 0 0 0 1 0\n"
        "\n",
        encoding="utf-8",
    )

    poses = load_poses(pose_file)

    assert poses.shape == (1, 4, 4)


def test_load_poses_empty_file_raises(tmp_path):
    pose_file = tmp_path / "00.txt"
    pose_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No poses found"):
        load_poses(pose_file)


def test_load_poses_wrong_column_count_reports_line_number(tmp_path):
    pose_file = tmp_path / "00.txt"
    bad_line = "1 0 0"
    pose_file.write_text(f"{bad_line}\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        load_poses(pose_file)

    message = str(exc_info.value)
    assert str(pose_file) in message
    assert "Line 1" in message
    assert bad_line in message
    assert "expected 12 pose values" in message
    assert "got 3" in message


def test_load_poses_non_numeric_reports_path_line_and_text(tmp_path):
    pose_file = tmp_path / "00.txt"
    bad_line = "1 0 0 nope 0 1 0 0 0 0 1 0"
    pose_file.write_text(f"{bad_line}\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        load_poses(pose_file)

    message = str(exc_info.value)
    assert str(pose_file) in message
    assert "Line 1" in message
    assert bad_line in message


def test_load_calibration_missing_camera_raises(tmp_path):
    calib = tmp_path / "calib.txt"
    calib.write_text("P0: 1 0 0 0 0 1 0 0 0 0 1 0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Camera P2 not found"):
        load_calibration(calib, camera="P2")


def test_load_calibration_wrong_column_count_raises(tmp_path):
    calib = tmp_path / "calib.txt"
    bad_line = "P2: 1 0 0"
    calib.write_text(f"{bad_line}\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        load_calibration(calib, camera="P2")

    message = str(exc_info.value)
    assert str(calib) in message
    assert "P2" in message
    assert bad_line in message
    assert "Expected 12 projection values" in message
    assert "got 3" in message


def test_load_calibration_non_numeric_reports_path_camera_and_text(tmp_path):
    calib = tmp_path / "calib.txt"
    bad_line = "P2: 1 0 0 bad 0 1 0 0 0 0 1 0"
    calib.write_text(f"{bad_line}\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        load_calibration(calib, camera="P2")

    message = str(exc_info.value)
    assert str(calib) in message
    assert "P2" in message
    assert bad_line in message
