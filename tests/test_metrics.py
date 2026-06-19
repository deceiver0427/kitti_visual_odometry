import numpy as np
import pytest

from src.metrics import absolute_translation_errors, relative_translation_errors, summarize_errors, rmse


def test_rmse_returns_zero_for_identical_arrays():
    values = np.array([0.0, 0.0, 0.0])
    assert rmse(values) == 0.0


def test_absolute_translation_errors():
    predicted = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]])
    ground_truth = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    errors = absolute_translation_errors(predicted, ground_truth)
    np.testing.assert_allclose(errors, np.array([0.0, np.sqrt(8.0)]))


def test_absolute_translation_errors_raise_for_mismatched_shapes():
    predicted = np.array([[0.0, 0.0, 0.0]])
    ground_truth = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="Shape mismatch"):
        absolute_translation_errors(predicted, ground_truth)


def test_absolute_translation_errors_raise_for_invalid_non_xyz_input():
    with pytest.raises(ValueError, match="Expected shape"):
        absolute_translation_errors(np.array([1.0, 2.0]), np.array([1.0, 2.0]))


def test_absolute_translation_errors_return_empty_array_for_empty_inputs():
    errors = absolute_translation_errors([], [])
    assert errors.shape == (0,)
    assert errors.dtype == float


def test_relative_translation_errors():
    predicted = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    ground_truth = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    errors = relative_translation_errors(predicted, ground_truth)
    np.testing.assert_allclose(errors, np.array([1.0, 1.0]))


def test_relative_translation_errors_return_empty_array_for_short_trajectories():
    errors = relative_translation_errors(np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]]))
    assert errors.shape == (0,)
    assert errors.dtype == float


def test_summarize_errors():
    summary = summarize_errors(np.array([1.0, 2.0, 3.0]))
    assert summary["mean"] == 2.0
    assert summary["max"] == 3.0
    np.testing.assert_allclose(summary["rmse"], np.sqrt((1.0 + 4.0 + 9.0) / 3.0))


def test_summarize_errors_returns_zero_summary_for_empty_errors():
    summary = summarize_errors(np.array([]))
    assert summary == {"mean": 0.0, "rmse": 0.0, "max": 0.0}
