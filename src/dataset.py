from pathlib import Path

import numpy as np


def list_image_files(image_dir):
    directory = Path(image_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Image path is not a directory: {directory}")
    files = sorted(directory.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"No PNG images found in: {directory}")
    return files


def load_calibration(calib_path, camera="P2"):
    path = Path(calib_path)
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    prefix = f"{camera}:"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            raw_values = line.split(":", 1)[1].split()
            try:
                values = [float(value) for value in raw_values]
            except ValueError as exc:
                raise ValueError(
                    f"Invalid numeric value in calibration file {path} "
                    f"for camera {camera}: {line}"
                ) from exc
            if len(values) != 12:
                raise ValueError(
                    f"Expected 12 projection values in calibration file {path} "
                    f"for camera {camera}, got {len(values)}: {line}"
                )
            projection = np.asarray(values, dtype=float).reshape(3, 4)
            return projection[:, :3]
    raise ValueError(f"Camera {camera} not found in calibration file: {path}")


def load_poses(pose_path):
    path = Path(pose_path)
    if not path.exists():
        raise FileNotFoundError(f"Pose file not found: {path}")
    poses = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            values = [float(value) for value in line.split()]
        except ValueError as exc:
            raise ValueError(
                f"Invalid numeric value in pose file {path} "
                f"on Line {line_number}: {line}"
            ) from exc
        if len(values) != 12:
            raise ValueError(
                f"Pose file {path} Line {line_number}: "
                f"expected 12 pose values, got {len(values)}: {line}"
            )
        pose = np.eye(4, dtype=float)
        pose[:3, :4] = np.asarray(values, dtype=float).reshape(3, 4)
        poses.append(pose)
    if not poses:
        raise ValueError(f"No poses found in: {path}")
    return np.stack(poses, axis=0)


def sequence_paths(data_root, sequence, camera="P0"):
    root = Path(data_root)
    sequence_dir = root / "sequences" / sequence
    camera_to_image_dir = {
        "P0": "image_0",
        "P1": "image_1",
        "P2": "image_2",
        "P3": "image_3",
    }
    if camera not in camera_to_image_dir:
        raise ValueError(f"Unsupported KITTI camera {camera}; expected one of P0, P1, P2, P3")
    return {
        "sequence_dir": sequence_dir,
        "image_dir": sequence_dir / camera_to_image_dir[camera],
        "calibration": sequence_dir / "calib.txt",
        "poses": root / "poses" / f"{sequence}.txt",
    }
