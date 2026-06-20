import numpy as np
import torch

from src.lightglue_matcher import matches_to_points


def test_matches_to_points_converts_lightglue_indices_to_point_arrays():
    features_prev = {"keypoints": torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])}
    features_curr = {"keypoints": torch.tensor([[[5.0, 6.0], [7.0, 8.0]]])}
    matches = torch.tensor([[0, 1], [1, 0]])

    points_prev, points_curr = matches_to_points(features_prev, features_curr, matches)

    np.testing.assert_allclose(points_prev, np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    np.testing.assert_allclose(points_curr, np.array([[7.0, 8.0], [5.0, 6.0]], dtype=np.float32))
    assert points_prev.dtype == np.float32
    assert points_curr.dtype == np.float32
