from dataclasses import dataclass

import cv2
import numpy as np

from src.features import (
    detect_and_compute,
    match_descriptors,
    matched_points,
)


@dataclass
class MatchResult:
    matcher_name: str
    points_prev: np.ndarray
    points_curr: np.ndarray
    keypoints_prev: list
    keypoints_curr: list
    matches: list

    @property
    def good_match_count(self):
        return int(len(self.matches))


def _empty_points():
    return np.empty((0, 2), dtype=np.float32)


def keypoints_from_points(points_prev, points_curr):
    previous = np.asarray(points_prev, dtype=np.float32)
    current = np.asarray(points_curr, dtype=np.float32)
    if previous.shape != current.shape or previous.ndim != 2 or previous.shape[1] != 2:
        raise ValueError(f"Expected matching point arrays with shape (N, 2), got {previous.shape} and {current.shape}")

    keypoints_prev = [cv2.KeyPoint(float(x), float(y), 1.0) for x, y in previous]
    keypoints_curr = [cv2.KeyPoint(float(x), float(y), 1.0) for x, y in current]
    matches = [
        cv2.DMatch(_queryIdx=index, _trainIdx=index, _distance=0.0)
        for index in range(len(previous))
    ]
    return keypoints_prev, keypoints_curr, matches


class OrbMatcher:
    name = "orb"

    def __init__(self, ratio_test=0.75):
        self.ratio_test = ratio_test

    def match(self, previous_image, current_image):
        keypoints_prev, descriptors_prev = detect_and_compute(previous_image)
        keypoints_curr, descriptors_curr = detect_and_compute(current_image)
        matches = match_descriptors(
            descriptors_prev,
            descriptors_curr,
            ratio_test=self.ratio_test,
        )
        points_prev, points_curr = matched_points(keypoints_prev, keypoints_curr, matches)
        return MatchResult(
            matcher_name=self.name,
            points_prev=points_prev,
            points_curr=points_curr,
            keypoints_prev=list(keypoints_prev),
            keypoints_curr=list(keypoints_curr),
            matches=list(matches),
        )


def build_matcher(name, **kwargs):
    normalized = name.lower()
    if normalized == "orb":
        return OrbMatcher(**kwargs)
    if normalized in {"lightglue", "superpoint-lightglue", "superpoint_lightglue"}:
        from src.lightglue_matcher import SuperPointLightGlueMatcher

        return SuperPointLightGlueMatcher(**kwargs)
    raise ValueError(f"Unknown matcher: {name}")
