import numpy as np
import pytest

from src.vo import (
    estimate_relative_pose,
    ground_truth_scale,
    pose_xyz,
    update_camera_pose,
)


def test_pose_xyz_extracts_translation():
    pose = np.eye(4)
    pose[:3, 3] = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(pose_xyz(pose), np.array([1.0, 2.0, 3.0]))


def test_ground_truth_scale_uses_translation_distance():
    previous_pose = np.eye(4)
    current_pose = np.eye(4)
    current_pose[:3, 3] = np.array([3.0, 4.0, 0.0])
    assert ground_truth_scale(previous_pose, current_pose) == 5.0


def test_update_camera_pose_applies_relative_motion():
    pose = np.eye(4)
    rotation = np.eye(3)
    translation = np.array([[1.0], [0.0], [0.0]])
    updated = update_camera_pose(pose, rotation, translation, scale=2.0)
    np.testing.assert_allclose(updated[:3, 3], np.array([2.0, 0.0, 0.0]))
    np.testing.assert_allclose(updated[:3, :3], np.eye(3))


def test_update_camera_pose_applies_translation_in_current_frame():
    pose = np.eye(4)
    angle = np.pi / 2.0
    pose[:3, :3] = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotation = np.eye(3)
    translation = np.array([[1.0], [0.0], [0.0]])

    updated = update_camera_pose(pose, rotation, translation, scale=2.0)

    np.testing.assert_allclose(updated[:3, 3], np.array([0.0, 2.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(updated[:3, :3], pose[:3, :3])


def test_update_camera_pose_applies_relative_rotation():
    pose = np.eye(4)
    angle_z = np.pi / 2.0
    current_rotation = np.array(
        [
            [np.cos(angle_z), -np.sin(angle_z), 0.0],
            [np.sin(angle_z), np.cos(angle_z), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    angle_x = np.pi / 2.0
    relative_rotation = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(angle_x), -np.sin(angle_x)],
            [0.0, np.sin(angle_x), np.cos(angle_x)],
        ]
    )
    pose[:3, :3] = current_rotation

    updated = update_camera_pose(pose, relative_rotation, np.zeros((3, 1)), scale=1.0)

    np.testing.assert_allclose(
        updated[:3, :3],
        current_rotation @ relative_rotation,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("points_prev", "points_curr", "match"),
    [
        (np.zeros(8), np.zeros((8, 2)), "expected matched point arrays with shape"),
        (np.zeros((8, 3)), np.zeros((8, 2)), "expected matched point arrays with shape"),
        (np.zeros((8, 2)), np.zeros((9, 2)), "point count mismatch"),
        (np.zeros((7, 2)), np.zeros((7, 2)), "expected matched point arrays with shape"),
    ],
)
def test_estimate_relative_pose_invalid_point_shape_raises_value_error(
    points_prev,
    points_curr,
    match,
):
    with pytest.raises(ValueError, match=match):
        estimate_relative_pose(points_prev, points_curr, np.eye(3))
