# KITTI 单目视觉里程计项目总结

## 项目定位

本项目面向 AI+导航/机器人定位方向，基于 KITTI Odometry 公开数据集实现单目视觉里程计实验流程。项目重点不是简单运行开源 demo，而是完整串联数据准备、相机标定解析、图像特征提取、特征匹配、相对位姿恢复、轨迹累积、误差评估与报告生成，并进一步加入 SuperPoint + LightGlue 深度特征匹配与 ORB 基线对比。

它适合作为简历中的第二个项目，与本科毕设“UGV GNSS/IMU 位姿预测”形成互补：

- 毕设项目突出多源传感器数据、时序建模、姿态预测和物理约束损失。
- KITTI 项目突出视觉定位、几何计算、公开数据集评估和工程可复现流程。

## 技术路线

1. 数据准备：下载 KITTI Odometry grayscale、calibration、poses 数据包，提取 `sequence 00 / image_0`。
2. 标定解析：读取 `calib.txt` 中的 `P0` 投影矩阵，提取相机内参。
3. 特征提取：使用 ORB 提取相邻帧关键点与描述子；升级版支持 SuperPoint 深度特征。
4. 特征匹配：ORB 使用 KNN matching 与 ratio test 过滤异常匹配；升级版支持 LightGlue 深度特征匹配。
5. 位姿估计：基于本质矩阵估计和 `recoverPose` 恢复相邻帧旋转和平移方向。
6. 尺度处理：利用 ground truth 相邻帧位移恢复单目 VO 的相对尺度。
7. 轨迹评估：累积相对位姿，输出轨迹对比图、平移误差曲线、指标表和实验报告。

## 当前实验结果

实验设置：KITTI Odometry `sequence 00`，灰度相机 `P0`，前 `200` 帧。

| 指标 | 数值 |
| --- | ---: |
| 帧数 | 200 |
| 失败帧对 | 0 |
| 绝对轨迹 RMSE | 8.433 m |
| 绝对轨迹平均误差 | 6.861 m |
| 相对平移 RMSE | 0.242 m |
| 相对平移平均误差 | 0.166 m |

## ORB 与 SuperPoint/LightGlue 对比

实验设置：KITTI Odometry `sequence 00`，灰度相机 `P0`，前 `50` 帧。

| 方法 | 失败帧对 | 相对平移 RMSE | 相对平移平均误差 | 平均匹配数 | 平均内点率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ORB | 0 | 0.335 m | 0.167 m | 1113.4 | 0.740 |
| SuperPoint + LightGlue | 0 | 0.039 m | 0.036 m | 743.1 | 0.882 |

结果说明：SuperPoint + LightGlue 的原始匹配数少于 ORB，但匹配内点率更高，短时相对平移误差更低。该对比能体现项目从传统几何 VO 复现升级为 AI 特征匹配增强的视觉定位实验。

## 产出文件

- `outputs/figures/feature_matches_sample.png`：特征匹配样例图
- `outputs/figures/trajectory_comparison.png`：预测轨迹与 ground truth 对比图
- `outputs/figures/translation_error_curve.png`：平移误差曲线
- `outputs/tables/metrics_summary.csv`：实验指标表
- `outputs/reports/experiment_report.md`：自动生成实验报告
- `outputs/matcher_comparison/matcher_comparison.csv`：ORB 与 SuperPoint/LightGlue 对比表

## 简历写法

项目名称：基于 KITTI Odometry 的单目视觉里程计与轨迹误差评估

- 基于 KITTI Odometry 数据集实现单目视觉里程计流程，完成图像读取、相机标定解析、ORB 特征提取、特征匹配与异常匹配过滤。
- 基于本质矩阵估计和 `recoverPose` 恢复相邻帧相机位姿，并累积得到车辆运动轨迹；在 `00` 序列前 200 帧实验中实现 `failed_pairs=0`。
- 引入 SuperPoint + LightGlue 深度特征匹配，与 ORB 基线在前 50 帧上对比；LightGlue 相对平移 RMSE 为 0.039 m，平均内点率 0.882，高于 ORB 的 0.740。
- 使用 ground truth 轨迹进行尺度恢复与误差评估，输出轨迹对比图、平移误差曲线、指标表和实验报告，形成可复现实验闭环。

## 面试讲法

如果面试官问“这个项目你做了什么”，可以这样回答：

我基于 KITTI Odometry 做了一个单目视觉里程计实验项目，从数据下载整理、相机标定解析、特征提取和匹配，到本质矩阵估计、`recoverPose` 位姿恢复、轨迹累积和误差评估都做成了可复现脚本。第一版用 ORB 做传统特征匹配；升级版加入 SuperPoint + LightGlue，与 ORB 在同一套 VO 流程下比较匹配数量、内点率和相对平移误差。因为单目视觉无法仅靠图像恢复真实尺度，所以我使用 ground truth 相邻帧位移做尺度恢复，并重点评估短时相对位姿估计效果。目前 ORB 在 `00` 序列前 200 帧上没有失败帧对，相对平移 RMSE 为 0.242 m；在前 50 帧对比中，LightGlue 相对平移 RMSE 为 0.039 m，平均内点率 0.882。这个项目主要补充我在视觉定位、AI 特征匹配和公开数据集评估方面的经历。
