# KITTI Visual Odometry And Trajectory Error Evaluation

This project implements a monocular visual odometry pipeline on the KITTI Odometry dataset. It is designed as an AI + navigation resume project, using camera-based localization as a complementary project to GNSS/IMU pose prediction.

## Features

- Load KITTI images, calibration files, and ground-truth poses.
- Extract ORB features from image frames.
- Optionally extract SuperPoint features and match them with LightGlue.
- Match visual features and filter unreliable correspondences.
- Estimate the Essential Matrix between adjacent frames.
- Recover relative camera pose with `recoverPose`.
- Accumulate relative poses into a trajectory.
- Use ground-truth relative translation scale for monocular trajectory scaling.
- Output matching visualization, trajectory comparison, error curve, metrics table, and experiment report.

## Dataset Download And Placement

For this project, download the grayscale KITTI Odometry package first. It is much smaller than the color package and works with the default `--camera P0` setting.

Domestic options:

- OpenDataLab: <https://opendatalab.com/OpenDataLab/KITTI_Odometry_2012>
- Baidu Netdisk mirror for `data_odometry_gray.zip`: <https://pan.baidu.com/s/1ecGfOSZpfXNtif7RWikhMg>, code `du1t`

Small official files, usually fast enough:

- Calibration: <https://www.cvlibs.net/download.php?file=data_odometry_calib.zip>
- Ground-truth poses: <https://www.cvlibs.net/download.php?file=data_odometry_poses.zip>

Put the downloaded archives here:

```text
data/downloads/
  data_odometry_gray.zip
  data_odometry_calib.zip
  data_odometry_poses.zip
```

Then extract only sequence `00` for this project:

```powershell
D:\ANACONDA\envs\vehicle_env\python.exe -m src.prepare_kitti_data --downloads-dir data\downloads --output-dir data\raw\kitti_odometry --sequence 00 --camera P0
```

Place the KITTI Odometry dataset under `data/raw/kitti_odometry/`:

```text
data/raw/kitti_odometry/
  sequences/
    00/
      calib.txt
      image_0/
        000000.png
        000001.png
  poses/
    00.txt
```

The default command uses KITTI camera `P0`, which corresponds to the grayscale `image_0` folder. If you use the color image package, place `image_2` instead and run with `--camera P2`.

After extraction, keep the KITTI folder names `sequences/` and `poses/` under `data/raw/kitti_odometry/`.

## Environment

Install dependencies with the project Python environment:

```powershell
D:\ANACONDA\envs\vehicle_env\python.exe -m pip install -r requirements.txt
```

## Run Tests

```powershell
D:\ANACONDA\envs\vehicle_env\python.exe -m pytest tests -q
```

## Run Pipeline

```powershell
D:\ANACONDA\envs\vehicle_env\python.exe -m src.run_pipeline --sequence 00 --camera P0 --max-frames 200
```

If you run with grayscale data, keep `--camera P0`. If you run with color data, use `--camera P2`.

To run the SuperPoint/LightGlue matcher:

```powershell
D:\ANACONDA\envs\vehicle_env\python.exe -m src.run_pipeline --sequence 00 --camera P0 --max-frames 50 --matcher lightglue
```

To compare ORB with SuperPoint/LightGlue in one command:

```powershell
D:\ANACONDA\envs\vehicle_env\python.exe -m src.run_comparison --matchers orb lightglue --sequence 00 --camera P0 --max-frames 50 --data-root data\raw\kitti_odometry --output-root outputs\matcher_comparison
```

## Outputs

The pipeline writes experiment artifacts to the output directory, including:

- `feature_matches_sample.png`
- `trajectory_comparison.png`
- `translation_error_curve.png`
- `metrics_summary.csv`
- `experiment_report.md`

## Current Experiment Result

Validated on KITTI Odometry sequence `00`, grayscale camera `P0`, first `200` frames:

| Metric | Value |
| --- | ---: |
| Frame count | 200 |
| Failed frame pairs | 0 |
| Absolute RMSE | 8.433 m |
| Absolute mean error | 6.861 m |
| Relative RMSE | 0.242 m |
| Relative mean error | 0.166 m |

The absolute trajectory error grows over time because this MVP is a pure frame-to-frame monocular visual odometry pipeline. The relative error is more useful for explaining short-term pose estimation quality in interviews.

## ORB vs SuperPoint/LightGlue Comparison

Validated on KITTI Odometry sequence `00`, grayscale camera `P0`, first `50` frames:

| Matcher | Failed pairs | Relative RMSE | Relative mean | Mean good matches | Mean inlier ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| ORB | 0 | 0.335 m | 0.167 m | 1113.4 | 0.740 |
| SuperPoint + LightGlue | 0 | 0.039 m | 0.036 m | 743.1 | 0.882 |

The deep matcher produces fewer raw matches than ORB but a higher successful inlier ratio and lower short-term relative translation error on this slice. This makes the project a stronger AI + visual localization example than a traditional ORB-only VO reproduction.

## Interview Talking Points

- I built a complete visual odometry pipeline rather than only running a demo: dataset preparation, calibration parsing, feature extraction, matching, pose recovery, trajectory accumulation, metric evaluation, and report generation are all scripted.
- I used KITTI ground-truth poses only for scale recovery and evaluation, and can explain why monocular VO cannot recover metric scale from images alone.
- I handled Windows Chinese-path compatibility by avoiding OpenCV file-path I/O and using byte-level image read/write before OpenCV decoding/encoding.
- This project complements my UGV GNSS/IMU thesis project: the thesis focuses on multi-source pose data and navigation experiments, while this project adds camera-based localization and public-dataset evaluation.
- I upgraded the ORB baseline with SuperPoint + LightGlue to compare traditional feature matching and deep feature matching under the same Essential Matrix / `recoverPose` trajectory pipeline.

## Note On Monocular Scale

Monocular visual odometry cannot recover metric scale from images alone. This MVP uses ground-truth relative translation scale for educational and evaluation purposes.

## Resume Bullets

1. 基于 KITTI Odometry 数据集实现单目视觉里程计流程，完成图像读取、相机标定解析、ORB 特征提取、特征匹配与异常匹配过滤。
2. 基于本质矩阵估计和 `recoverPose` 恢复相邻帧相机位姿，并累积得到车辆运动轨迹；在 `00` 序列前 200 帧 ORB 实验中实现 `failed_pairs=0`。
3. 引入 SuperPoint + LightGlue 深度特征匹配，与 ORB 基线在前 50 帧上对比；LightGlue 相对平移 RMSE 为 0.039 m，平均内点率 0.882，高于 ORB 的 0.740。
4. 使用 ground truth 轨迹进行尺度恢复与误差评估，输出轨迹对比图、平移误差曲线、指标表和实验报告，形成可复现实验闭环。
