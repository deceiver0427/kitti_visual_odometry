import cv2
import numpy as np
import pytest

from src.features import (
    create_orb,
    detect_and_compute,
    draw_matches,
    match_descriptors,
    matched_points,
)


def test_create_orb_returns_detector():
    detector = create_orb(nfeatures=100)
    assert detector is not None


def test_detect_and_compute_rejects_none_image():
    with pytest.raises(ValueError, match="image must not be None"):
        detect_and_compute(None)


def test_detect_and_compute_returns_empty_descriptor_array_when_no_features():
    image = np.zeros((32, 32), dtype=np.uint8)

    keypoints, descriptors = detect_and_compute(image)

    assert keypoints == ()
    assert descriptors.shape == (0, 32)
    assert descriptors.dtype == np.uint8


def test_match_descriptors_applies_ratio_test_and_sorts_by_distance():
    descriptors_prev = np.array(
        [
            [0] * 32,
            [255] * 32,
            [15] * 32,
        ],
        dtype=np.uint8,
    )
    descriptors_curr = np.array(
        [
            [0] * 32,
            [1] * 32,
            [255] * 32,
            [254] * 32,
            [240] * 32,
            [15] * 32,
        ],
        dtype=np.uint8,
    )

    matches = match_descriptors(descriptors_prev, descriptors_curr)

    assert [match.queryIdx for match in matches] == [0, 1, 2]
    assert [match.trainIdx for match in matches] == [0, 2, 5]
    assert [match.distance for match in matches] == sorted(match.distance for match in matches)


def test_match_descriptors_returns_empty_for_empty_inputs():
    descriptors = np.zeros((1, 32), dtype=np.uint8)
    assert match_descriptors(np.empty((0, 32), dtype=np.uint8), descriptors) == []
    assert match_descriptors(descriptors, np.empty((0, 32), dtype=np.uint8)) == []


def test_matched_points_extracts_float32_point_arrays():
    keypoints_prev = [cv2.KeyPoint(1.5, 2.5, 1), cv2.KeyPoint(3.5, 4.5, 1)]
    keypoints_curr = [cv2.KeyPoint(5.5, 6.5, 1), cv2.KeyPoint(7.5, 8.5, 1)]
    matches = [
        cv2.DMatch(_queryIdx=1, _trainIdx=0, _distance=1.0),
        cv2.DMatch(_queryIdx=0, _trainIdx=1, _distance=2.0),
    ]

    points_prev, points_curr = matched_points(keypoints_prev, keypoints_curr, matches)

    np.testing.assert_allclose(points_prev, np.array([[3.5, 4.5], [1.5, 2.5]], dtype=np.float32))
    np.testing.assert_allclose(points_curr, np.array([[5.5, 6.5], [7.5, 8.5]], dtype=np.float32))
    assert points_prev.dtype == np.float32
    assert points_curr.dtype == np.float32


def test_matched_points_returns_empty_point_arrays_for_empty_matches():
    points_prev, points_curr = matched_points([], [], [])

    assert points_prev.shape == (0, 2)
    assert points_curr.shape == (0, 2)
    assert points_prev.dtype == np.float32
    assert points_curr.dtype == np.float32


def test_draw_matches_returns_combined_image():
    image_prev = np.zeros((20, 20), dtype=np.uint8)
    image_curr = np.zeros((20, 20), dtype=np.uint8)
    keypoints_prev = [cv2.KeyPoint(5.0, 5.0, 1)]
    keypoints_curr = [cv2.KeyPoint(6.0, 6.0, 1)]
    matches = [cv2.DMatch(_queryIdx=0, _trainIdx=0, _distance=1.0)]

    drawn = draw_matches(image_prev, keypoints_prev, image_curr, keypoints_curr, matches)

    assert drawn.shape[0] == 20
    assert drawn.shape[1] == 40
