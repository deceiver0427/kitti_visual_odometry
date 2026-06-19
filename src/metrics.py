import numpy as np


def _as_xyz_array(values):
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return np.empty((0, 3), dtype=float)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"Expected shape (N, 3), got {array.shape}")
    return array


def rmse(values):
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(array))))


def absolute_translation_errors(predicted_xyz, ground_truth_xyz):
    predicted = _as_xyz_array(predicted_xyz)
    ground_truth = _as_xyz_array(ground_truth_xyz)
    if predicted.shape != ground_truth.shape:
        raise ValueError(f"Shape mismatch: {predicted.shape} vs {ground_truth.shape}")
    return np.linalg.norm(predicted - ground_truth, axis=1)


def relative_translation_errors(predicted_xyz, ground_truth_xyz):
    predicted = _as_xyz_array(predicted_xyz)
    ground_truth = _as_xyz_array(ground_truth_xyz)
    if predicted.shape != ground_truth.shape:
        raise ValueError(f"Shape mismatch: {predicted.shape} vs {ground_truth.shape}")
    if len(predicted) < 2:
        return np.array([], dtype=float)
    predicted_delta = np.diff(predicted, axis=0)
    ground_truth_delta = np.diff(ground_truth, axis=0)
    return np.linalg.norm(predicted_delta - ground_truth_delta, axis=1)


def summarize_errors(errors):
    array = np.asarray(errors, dtype=float)
    if array.size == 0:
        return {"mean": 0.0, "rmse": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(array)),
        "rmse": rmse(array),
        "max": float(np.max(array)),
    }
