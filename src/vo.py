import numpy as np


def pose_xyz(pose):
    array = np.asarray(pose, dtype=float)
    if array.shape != (4, 4):
        raise ValueError(f"Expected pose shape (4, 4), got {array.shape}")
    return array[:3, 3].copy()


def ground_truth_scale(previous_pose, current_pose):
    delta = pose_xyz(current_pose) - pose_xyz(previous_pose)
    return float(np.linalg.norm(delta))


def update_camera_pose(current_pose, rotation, translation, scale):
    pose = np.asarray(current_pose, dtype=float).copy()
    rotation = np.asarray(rotation, dtype=float)
    translation = np.asarray(translation, dtype=float).reshape(3)
    if pose.shape != (4, 4):
        raise ValueError(f"Expected current_pose shape (4, 4), got {pose.shape}")
    if rotation.shape != (3, 3):
        raise ValueError(f"Expected rotation shape (3, 3), got {rotation.shape}")
    updated = np.eye(4, dtype=float)
    updated[:3, :3] = pose[:3, :3] @ rotation
    updated[:3, 3] = pose[:3, 3] + pose[:3, :3] @ (translation * float(scale))
    return updated


def _as_matched_points(points_prev, points_curr):
    prev = np.asarray(points_prev, dtype=np.float32)
    curr = np.asarray(points_curr, dtype=np.float32)
    if prev.ndim != 2 or curr.ndim != 2 or prev.shape[1] != 2 or curr.shape[1] != 2:
        raise ValueError("expected matched point arrays with shape (N, 2)")
    if prev.shape[0] != curr.shape[0]:
        raise ValueError("point count mismatch")
    if prev.shape[0] < 8:
        raise ValueError("expected matched point arrays with shape (N, 2), N >= 8")
    return prev, curr


def estimate_relative_pose(
    points_prev,
    points_curr,
    camera_matrix,
    ransac_prob=0.999,
    ransac_threshold=1.0,
):
    prev, curr = _as_matched_points(points_prev, points_curr)

    import cv2

    # Return motion used to accumulate the previous camera pose into the current
    # pose; argument order matches update_camera_pose(rotation, translation).
    essential, mask = cv2.findEssentialMat(
        curr,
        prev,
        camera_matrix,
        method=cv2.RANSAC,
        prob=ransac_prob,
        threshold=ransac_threshold,
    )
    if essential is None:
        raise RuntimeError("Essential matrix estimation failed")
    _, rotation, translation, pose_mask = cv2.recoverPose(
        essential,
        curr,
        prev,
        camera_matrix,
    )
    return rotation, translation, pose_mask
