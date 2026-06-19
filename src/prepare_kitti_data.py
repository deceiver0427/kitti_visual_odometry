import argparse
from pathlib import Path
from zipfile import ZipFile


CAMERA_TO_IMAGE_DIR = {
    "P0": "image_0",
    "P1": "image_1",
    "P2": "image_2",
    "P3": "image_3",
}


def _require_zip(downloads_dir, file_name):
    path = Path(downloads_dir) / file_name
    if not path.exists():
        raise FileNotFoundError(f"Required KITTI archive not found: {path}")
    return path


def _extract_matching_members(zip_path, source_prefix, output_dir):
    count = 0
    output_dir = Path(output_dir)
    with ZipFile(zip_path) as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.startswith(source_prefix):
                continue
            relative_path = Path(member.filename).relative_to(source_prefix)
            target_path = output_dir / relative_path
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target_path.open("wb") as target:
                target.write(source.read())
            count += 1
    return count


def _extract_single_member(zip_path, member_name, output_path):
    output_path = Path(output_path)
    with ZipFile(zip_path) as archive:
        try:
            data = archive.read(member_name)
        except KeyError as exc:
            raise FileNotFoundError(f"{member_name} not found in {zip_path}") from exc
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(data)
    return 1


def prepare_kitti_data(downloads_dir, output_dir, sequence="00", camera="P0"):
    downloads_dir = Path(downloads_dir)
    output_dir = Path(output_dir)
    if camera not in CAMERA_TO_IMAGE_DIR:
        raise ValueError(f"Unsupported KITTI camera {camera}; expected one of P0, P1, P2, P3")

    image_dir_name = CAMERA_TO_IMAGE_DIR[camera]
    gray_zip = _require_zip(downloads_dir, "data_odometry_gray.zip")
    poses_zip = _require_zip(downloads_dir, "data_odometry_poses.zip")
    calib_zip = _require_zip(downloads_dir, "data_odometry_calib.zip")

    sequence_dir = output_dir / "sequences" / sequence
    images = _extract_matching_members(
        gray_zip,
        f"dataset/sequences/{sequence}/{image_dir_name}/",
        sequence_dir / image_dir_name,
    )
    pose = _extract_single_member(
        poses_zip,
        f"dataset/poses/{sequence}.txt",
        output_dir / "poses" / f"{sequence}.txt",
    )
    calibration = _extract_single_member(
        calib_zip,
        f"dataset/sequences/{sequence}/calib.txt",
        sequence_dir / "calib.txt",
    )

    if images == 0:
        raise FileNotFoundError(
            f"No images found for sequence {sequence} camera {camera} in {gray_zip}"
        )

    return {"images": images, "pose": pose, "calibration": calibration}


def main():
    parser = argparse.ArgumentParser(description="Extract one KITTI Odometry sequence for this project.")
    parser.add_argument("--downloads-dir", default="data/downloads")
    parser.add_argument("--output-dir", default="data/raw/kitti_odometry")
    parser.add_argument("--sequence", default="00")
    parser.add_argument("--camera", default="P0", choices=sorted(CAMERA_TO_IMAGE_DIR))
    args = parser.parse_args()

    summary = prepare_kitti_data(
        args.downloads_dir,
        args.output_dir,
        sequence=args.sequence,
        camera=args.camera,
    )
    print(
        "Extracted sequence {sequence} camera {camera}: "
        "{images} images, {pose} pose file, {calibration} calibration file".format(
            sequence=args.sequence,
            camera=args.camera,
            **summary,
        )
    )


if __name__ == "__main__":
    main()
