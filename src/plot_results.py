from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_trajectory_plot(predicted_xyz, ground_truth_xyz, output_path):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    predicted = np.asarray(predicted_xyz, dtype=float)
    ground_truth = np.asarray(ground_truth_xyz, dtype=float)
    plt.figure(figsize=(8, 6))
    plt.plot(ground_truth[:, 0], ground_truth[:, 2], label="Ground truth", linewidth=2)
    plt.plot(predicted[:, 0], predicted[:, 2], label="Visual odometry", linewidth=2)
    plt.xlabel("x / m")
    plt.ylabel("z / m")
    plt.title("KITTI Monocular Visual Odometry Trajectory")
    plt.axis("equal")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def save_error_curve(errors, output_path, title="Translation Error Curve"):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(errors, dtype=float)
    plt.figure(figsize=(8, 4))
    plt.plot(values, linewidth=1.8)
    plt.xlabel("Frame index")
    plt.ylabel("Translation error / m")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()
