import cv2
import numpy as np

from src.matchers import MatchResult, keypoints_from_points


def _import_lightglue():
    try:
        import torch
        from lightglue import LightGlue, SuperPoint
        from lightglue.utils import numpy_image_to_torch
    except ImportError as exc:
        raise ImportError(
            "SuperPoint/LightGlue matcher requires LightGlue. Install it with: "
            "python -m pip install git+https://github.com/cvg/LightGlue.git"
        ) from exc
    return torch, LightGlue, SuperPoint, numpy_image_to_torch


def matches_to_points(features_prev, features_curr, matches):
    match_indices = matches.detach().cpu().numpy().astype(int)
    keypoints_prev = features_prev["keypoints"][0].detach().cpu().numpy()
    keypoints_curr = features_curr["keypoints"][0].detach().cpu().numpy()
    if len(match_indices) == 0:
        empty = np.empty((0, 2), dtype=np.float32)
        return empty, empty.copy()
    points_prev = keypoints_prev[match_indices[:, 0]].astype(np.float32)
    points_curr = keypoints_curr[match_indices[:, 1]].astype(np.float32)
    return points_prev, points_curr


class SuperPointLightGlueMatcher:
    name = "superpoint_lightglue"

    def __init__(self, max_num_keypoints=1024, device=None):
        torch, LightGlue, SuperPoint, numpy_image_to_torch = _import_lightglue()
        self.torch = torch
        self.numpy_image_to_torch = numpy_image_to_torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = SuperPoint(max_num_keypoints=max_num_keypoints).eval().to(self.device)
        self.matcher = LightGlue(features="superpoint").eval().to(self.device)

    def _to_tensor(self, image):
        if image is None:
            raise ValueError("image must not be None")
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return self.numpy_image_to_torch(gray)[None].to(self.device)

    def match(self, previous_image, current_image):
        image_prev = self._to_tensor(previous_image)
        image_curr = self._to_tensor(current_image)
        with self.torch.inference_mode():
            features_prev = self.extractor.extract(image_prev)
            features_curr = self.extractor.extract(image_curr)
            matched = self.matcher({"image0": features_prev, "image1": features_curr})
        points_prev, points_curr = matches_to_points(
            features_prev,
            features_curr,
            matched["matches"][0],
        )
        keypoints_prev, keypoints_curr, matches = keypoints_from_points(points_prev, points_curr)
        return MatchResult(
            matcher_name=self.name,
            points_prev=points_prev,
            points_curr=points_curr,
            keypoints_prev=keypoints_prev,
            keypoints_curr=keypoints_curr,
            matches=matches,
        )
