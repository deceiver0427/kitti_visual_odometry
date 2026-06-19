import numpy as np

from src.plot_results import save_error_curve, save_trajectory_plot


def test_save_trajectory_plot_writes_image_file(tmp_path):
    output = tmp_path / "figures" / "trajectory.png"
    predicted = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 2.0]])
    ground_truth = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 2.5]])

    save_trajectory_plot(predicted, ground_truth, output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_save_error_curve_writes_image_file(tmp_path):
    output = tmp_path / "figures" / "errors.png"

    save_error_curve([0.0, 1.0, 0.5], output, title="Test Errors")

    assert output.exists()
    assert output.stat().st_size > 0
