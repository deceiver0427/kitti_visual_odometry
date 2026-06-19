from pathlib import Path
from zipfile import ZipFile

from src.prepare_kitti_data import prepare_kitti_data


def write_zip(path, files):
    with ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)


def test_prepare_kitti_data_extracts_sequence_pose_and_calibration(tmp_path):
    downloads = tmp_path / "downloads"
    output = tmp_path / "kitti_odometry"
    downloads.mkdir()

    write_zip(
        downloads / "data_odometry_gray.zip",
        {
            "dataset/sequences/00/image_0/000000.png": b"image0",
            "dataset/sequences/00/image_0/000001.png": b"image1",
            "dataset/sequences/01/image_0/000000.png": b"skip",
        },
    )
    write_zip(
        downloads / "data_odometry_poses.zip",
        {
            "dataset/poses/00.txt": "pose00",
            "dataset/poses/01.txt": "pose01",
        },
    )
    write_zip(
        downloads / "data_odometry_calib.zip",
        {
            "dataset/sequences/00/calib.txt": "P0: 1 0 0 0 0 1 0 0 0 0 1 0",
            "dataset/sequences/01/calib.txt": "skip",
        },
    )

    summary = prepare_kitti_data(downloads, output, sequence="00", camera="P0")

    assert (output / "sequences" / "00" / "image_0" / "000000.png").read_bytes() == b"image0"
    assert (output / "sequences" / "00" / "image_0" / "000001.png").read_bytes() == b"image1"
    assert not (output / "sequences" / "01").exists()
    assert (output / "poses" / "00.txt").read_text(encoding="utf-8") == "pose00"
    assert "P0:" in (output / "sequences" / "00" / "calib.txt").read_text(encoding="utf-8")
    assert summary["images"] == 2
    assert summary["pose"] == 1
    assert summary["calibration"] == 1


def test_prepare_kitti_data_reports_missing_zip(tmp_path):
    downloads = tmp_path / "downloads"
    output = tmp_path / "kitti_odometry"
    downloads.mkdir()

    try:
        prepare_kitti_data(downloads, output, sequence="00", camera="P0")
    except FileNotFoundError as exc:
        assert "data_odometry_gray.zip" in str(exc)
    else:
        raise AssertionError("Expected FileNotFoundError")
