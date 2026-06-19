import cv2
import numpy as np


def create_orb(nfeatures=2500):
    return cv2.ORB_create(nfeatures=nfeatures)


def detect_and_compute(image, detector=None):
    if image is None:
        raise ValueError("image must not be None")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = detector or create_orb()
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        descriptors = np.empty((0, 32), dtype=np.uint8)
    return keypoints, descriptors


def match_descriptors(descriptors_prev, descriptors_curr, ratio_test=0.75):
    if len(descriptors_prev) == 0 or len(descriptors_curr) == 0:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = matcher.knnMatch(descriptors_prev, descriptors_curr, k=2)
    good_matches = []
    for pair in knn_matches:
        if len(pair) != 2:
            continue
        first, second = pair
        if first.distance < ratio_test * second.distance:
            good_matches.append(first)
    return sorted(good_matches, key=lambda match: match.distance)


def matched_points(keypoints_prev, keypoints_curr, matches):
    if not matches:
        empty_points = np.empty((0, 2), dtype=np.float32)
        return empty_points, empty_points.copy()
    points_prev = np.float32([keypoints_prev[match.queryIdx].pt for match in matches])
    points_curr = np.float32([keypoints_curr[match.trainIdx].pt for match in matches])
    return points_prev, points_curr


def draw_matches(image_prev, keypoints_prev, image_curr, keypoints_curr, matches, max_matches=80):
    selected = list(matches[:max_matches])
    return cv2.drawMatches(
        image_prev,
        keypoints_prev,
        image_curr,
        keypoints_curr,
        selected,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
