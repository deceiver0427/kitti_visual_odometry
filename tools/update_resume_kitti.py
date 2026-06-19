import os
from pathlib import Path

from docx import Document


REPLACEMENTS = {
    "求职定位：AI 算法、导航定位、自动驾驶/机器人算法实习。已完成无人车 GNSS/IMU 位姿预测毕设与 EuRoC 公开数据集复现实验，熟悉 PyTorch 时序建模、四元数姿态表示、误差评估与消融实验。": (
        "求职定位：AI 算法、导航定位、自动驾驶/机器人算法实习。已完成无人车 GNSS/IMU 位姿预测毕设与 KITTI 单目视觉里程计项目，熟悉 PyTorch 时序建模、四元数姿态表示、视觉里程计、误差评估与可复现实验流程。"
    ),
    "基于 EuRoC MAV 公开数据集的 IMU 姿态预测复现实验": (
        "基于 KITTI Odometry 的单目视觉里程计与轨迹误差评估"
    ),
    "完成 EuRoC MAV 数据解压、IMU/ground truth 对齐、滑动窗口样本构建与训练集标准化，搭建可复现实验流程。": (
        "基于 KITTI Odometry 数据集实现单目视觉里程计流程，完成数据整理、相机标定解析、ORB 特征提取、特征匹配与异常匹配过滤。"
    ),
    "实现 LSTM、BiLSTM、CNN-BiLSTM-Attention 对比实验，增强模型较 LSTM 将姿态 RMSE 从 27.00 deg 降至 21.04 deg。": (
        "基于本质矩阵估计与 recoverPose 恢复相邻帧相机位姿，在 00 序列前 200 帧实验中 failed_pairs=0，输出轨迹对比图、误差曲线和指标表。"
    ),
}


def replace_in_paragraph(paragraph, old, new):
    original_text = paragraph.text
    if old not in original_text:
        return False
    if len(paragraph.runs) == 1 and old in paragraph.runs[0].text:
        paragraph.runs[0].text = paragraph.runs[0].text.replace(old, new)
        return True

    first_run = paragraph.runs[0] if paragraph.runs else paragraph.add_run()
    for run in paragraph.runs:
        run.text = ""
    first_run.text = original_text.replace(old, new)
    return True


def update_resume(src_path, out_path):
    document = Document(str(src_path))
    counts = {old: 0 for old in REPLACEMENTS}

    for paragraph in document.paragraphs:
        for old, new in REPLACEMENTS.items():
            if replace_in_paragraph(paragraph, old, new):
                counts[old] += 1

    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for old, new in REPLACEMENTS.items():
                        if replace_in_paragraph(paragraph, old, new):
                            counts[old] += 1

    missing = [old for old, count in counts.items() if count == 0]
    if missing:
        raise RuntimeError("Missing expected text: " + " | ".join(missing))

    document.save(str(out_path))
    return counts


if __name__ == "__main__":
    source = Path(os.environ["SRC_DOCX"])
    output = Path(os.environ["OUT_DOCX"])
    result = update_resume(source, output)
    print(output)
    for key, count in result.items():
        print(f"{count}: {key[:42]}")
