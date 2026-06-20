import numpy as np
import pytest

from src.matchers import OrbMatcher, build_matcher, keypoints_from_points


def test_build_matcher_returns_orb_matcher_by_default():
    matcher = build_matcher("orb")

    assert isinstance(matcher, OrbMatcher)
    assert matcher.name == "orb"


def test_build_matcher_rejects_unknown_matcher_name():
    with pytest.raises(ValueError, match="Unknown matcher"):
        build_matcher("not-a-matcher")


def test_keypoints_from_points_creates_opencv_keypoints_and_matches():
    points_prev = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)
    points_curr = np.array([[5.5, 6.5], [7.5, 8.5]], dtype=np.float32)

    keypoints_prev, keypoints_curr, matches = keypoints_from_points(points_prev, points_curr)

    assert [kp.pt for kp in keypoints_prev] == [(1.5, 2.5), (3.5, 4.5)]
    assert [kp.pt for kp in keypoints_curr] == [(5.5, 6.5), (7.5, 8.5)]
    assert [(match.queryIdx, match.trainIdx) for match in matches] == [(0, 0), (1, 1)]


def test_orb_matcher_returns_empty_result_for_blank_images():
    matcher = OrbMatcher()
    image = np.zeros((32, 32), dtype=np.uint8)

    result = matcher.match(image, image)

    assert result.matcher_name == "orb"
    assert result.points_prev.shape == (0, 2)
    assert result.points_curr.shape == (0, 2)
    assert result.good_match_count == 0
