# -*- coding: utf-8 -*-
"""
项目名称：GNSS/INS 组合导航可视化系统
文件名称：run_outage_experiment.py

主要功能：
1. 读取原始GNSS观测数据
2. 模拟不同时间长度的GNSS信号中断
3. 自动生成各实验组的YAML配置文件
4. 调用KF-GINS.exe进行组合导航解算
5. 分别保存各实验组的导航结果
6. 输出实验运行统计信息

注意：
本程序不修改官方原始数据，
也不会覆盖之前的Baseline实验结果。
"""

# ==================================================
# 1. 导入所需的Python库
# ==================================================

import numpy as np
import yaml
import subprocess
import time
import csv
from pathlib import Path
from datetime import datetime


# ==================================================
# 2. 设置项目文件路径
# ==================================================

# 项目根目录：D:\GNSS_INS
root = Path(__file__).resolve().parents[1]

# KF-GINS官方工程目录
project_dir = root / "KF-GINS"

# 官方原始数据目录
dataset_dir = project_dir / "dataset"

# 已经编译成功的C++可执行程序
exe_path = (
    project_dir / "bin" / "Release"
    / "KF-GINS.exe"
)

# 原始GNSS和IMU数据文件
gnss_path = dataset_dir / "GNSS-RTK.txt"
imu_path = dataset_dir / "Leador-A15.txt"

# 使用之前保存的基准实验配置
config_path = (
    root / "results" / "baseline"
    / "kf-gins.yaml"
)

# 基准实验导航结果
baseline_path = (
    root / "results" / "baseline"
    / "KF_GINS_Navresult.nav"
)

# 实验总目录
experiment_dir = root / "experiments"


# ==================================================
# 3. 检查实验所需文件
# ==================================================

required_files = [
    exe_path,
    gnss_path,
    imu_path,
    config_path,
    baseline_path
]

for path in required_files:

    if not path.is_file():
        raise FileNotFoundError(
            f"实验文件不存在：{path}"
        )

    print(f"文件检查通过：{path.name}")


# ==================================================
# 4. 设置GNSS中断实验参数
# ==================================================

# GNSS信号中断起始时刻，单位为GPS周内秒
outage_start = 456500.0

# 设置四种不同的GNSS中断时间，单位为秒
outage_durations = [10, 30, 60, 120]

# 每次运行创建独立目录，防止覆盖旧实验
run_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

run_dir = (
    experiment_dir / "gnss_outage" / run_id
)

run_dir.mkdir(parents=True, exist_ok=False)

print("\n实验结果保存目录：")
print(run_dir)


# ==================================================
# 5. 读取原始GNSS观测数据
# ==================================================

# 保留原始文本记录，
# 避免重新保存数值时改变数据精度
gnss_lines = [
    line
    for line in gnss_path.read_text(
        encoding="utf-8-sig"
    ).splitlines()
    if line.strip()
]

# GNSS文件第一列为GPS周内秒
gnss_time = np.array([
    float(line.split()[0])
    for line in gnss_lines
])

# 检查时间戳是否有效
if not np.isfinite(gnss_time).all():
    raise ValueError("GNSS时间戳存在无效数值")

# 检查GNSS时间戳是否严格递增
if np.any(np.diff(gnss_time) <= 0):
    raise ValueError("原始GNSS时间戳异常")

print("\n========== 原始GNSS数据 ==========")

print(f"观测记录总数：{len(gnss_lines):,}")

print(
    f"起始时间：{gnss_time[0]:.3f} s"
)

print(
    f"结束时间：{gnss_time[-1]:.3f} s"
)

print(
    "中位采样间隔："
    f"{np.median(np.diff(gnss_time)):.3f} s"
)


# ==================================================
# 6. 读取基准实验配置和时间序列
# ==================================================

# 使用PyYAML读取原始算法配置
with open(
    config_path, "r", encoding="utf-8-sig"
) as file:

    base_config = yaml.safe_load(file)

# 读取基准实验导航结果的时间列
baseline_time = np.loadtxt(
    baseline_path,
    usecols=(1,),
    ndmin=1
)

# 检查实验中断区间是否合理
if outage_start <= baseline_time[0]:

    raise ValueError(
        "中断起始时刻必须晚于导航解算起点"
    )

if (
    outage_start + max(outage_durations)
    >= baseline_time[-1]
):

    raise ValueError(
        "GNSS中断区间超出导航结果范围"
    )


# ==================================================
# 7. 定义单组GNSS中断实验函数
# ==================================================

def run_experiment(duration):
    """
    执行指定中断时长的GNSS失锁实验。

    duration：
        GNSS信号中断持续时间，单位为秒。
    """

    # 计算GNSS信号恢复时间
    outage_end = outage_start + duration

    # 设置实验名称
    name = f"outage_{duration}s"

    # 创建独立实验目录
    case_dir = run_dir / name
    case_dir.mkdir()

    # 创建导航结果输出目录
    output_dir = case_dir / "output"
    output_dir.mkdir()

    print("\n" + "=" * 55)
    print(f"开始实验：{name}")
    print("=" * 55)

    print(f"中断起点：{outage_start} s")
    print(f"中断终点：{outage_end} s")
    print(f"设定中断时长：{duration} s")


    # ----------------------------------------------
    # 7.1 模拟GNSS信号中断
    # ----------------------------------------------

    # 删除时间位于[start, end)的GNSS观测
    # 保留中断区间之外的所有记录
    keep = (
        (gnss_time < outage_start)
        | (gnss_time >= outage_end)
    )

    # 根据筛选结果保留原始观测文本
    filtered_lines = [
        line
        for line, valid in zip(
            gnss_lines, keep
        )
        if valid
    ]

    # 统计删除的GNSS记录数量
    removed_count = int(np.sum(~keep))

    if removed_count == 0:
        raise ValueError(
            "未删除任何GNSS观测，请检查实验时间"
        )

    # 检查中断前后是否都有GNSS数据
    before = gnss_time[
        gnss_time < outage_start
    ]

    after = gnss_time[
        gnss_time >= outage_end
    ]

    if len(before) == 0 or len(after) == 0:

        raise ValueError(
            "中断前后缺少有效GNSS数据"
        )

    # 记录中断前最后一次GNSS观测
    last_before = float(before[-1])

    # 记录中断后第一次GNSS观测
    first_after = float(after[0])

    # 实际GNSS观测间隔
    actual_gap = first_after - last_before

    # 保存修改后的GNSS数据
    new_gnss_path = case_dir / "GNSS-RTK.txt"

    new_gnss_path.write_text(
        "\n".join(filtered_lines) + "\n",
        encoding="utf-8"
    )

    print(f"原始GNSS记录：{len(gnss_lines)}")

    print(f"删除GNSS记录：{removed_count}")

    print(f"剩余GNSS记录：{len(filtered_lines)}")

    print(
        f"中断前最后观测：{last_before:.3f} s"
    )

    print(
        f"恢复后首次观测：{first_after:.3f} s"
    )

    print(
        f"实际观测间隔：{actual_gap:.3f} s"
    )


    # ----------------------------------------------
    # 7.2 自动生成实验配置文件
    # ----------------------------------------------

    # 复制基准实验配置
    config = base_config.copy()

    # IMU数据保持原始文件不变
    config["imupath"] = imu_path.as_posix()

    # GNSS改为当前实验组的数据
    config["gnsspath"] = (
        new_gnss_path.as_posix()
    )

    # 设置独立的结果输出目录
    config["outputpath"] = (
        output_dir.as_posix()
    )

    # 初始状态、滤波参数和处理时段
    # 全部沿用基准实验配置

    new_config_path = case_dir / "config.yaml"

    with open(
        new_config_path,
        "w",
        encoding="utf-8"
    ) as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False,
            allow_unicode=False
        )

    print("实验配置文件生成成功")


    # ----------------------------------------------
    # 7.3 自动调用C++组合导航程序
    # ----------------------------------------------

    print("\n正在运行KF-GINS组合导航算法...")

    # 记录程序开始运行的时间
    start_clock = time.perf_counter()

    # subprocess用于在Python中启动外部程序
    # check=True表示外部程序运行失败时抛出异常
    subprocess.run(
        [
            str(exe_path),
            str(new_config_path)
        ],
        cwd=str(project_dir),
        check=True
    )

    # 计算程序运行耗时
    elapsed = time.perf_counter() - start_clock


    # ----------------------------------------------
    # 7.4 检查实验输出文件
    # ----------------------------------------------

    output_names = [
        "KF_GINS_Navresult.nav",
        "KF_GINS_IMU_ERR.txt",
        "KF_GINS_STD.txt"
    ]

    for filename in output_names:

        path = output_dir / filename

        if (
            not path.is_file()
            or path.stat().st_size == 0
        ):

            raise RuntimeError(
                f"实验结果生成失败：{path}"
            )

    # 读取本次导航结果
    nav = np.loadtxt(
        output_dir / "KF_GINS_Navresult.nav",
        ndmin=2
    )

    # 检查导航结果是否包含无效值
    if (
        nav.shape[1] != 11
        or not np.isfinite(nav).all()
    ):

        raise ValueError(
            "实验导航结果数据异常"
        )

    # 验证实验组与基准组的时间序列一致
    if (
        len(nav) != len(baseline_time)
        or not np.allclose(
            nav[:, 1],
            baseline_time,
            rtol=0,
            atol=1e-6
        )
    ):

        raise ValueError(
            "实验组与基准组时间序列不一致"
        )

    sample_count = len(nav)

    print("\n实验运行成功！")

    print(f"实验名称：{name}")

    print(f"运行耗时：{elapsed:.3f} s")

    print(f"导航结果数量：{sample_count:,}")

    print(f"结果保存目录：{output_dir}")

    # 返回当前实验的统计信息
    return [
        name,
        outage_start,
        outage_end,
        duration,
        removed_count,
        last_before,
        first_after,
        actual_gap,
        sample_count,
        elapsed
    ]


# ==================================================
# 8. 执行全部GNSS失锁实验
# ==================================================

experiment_summary = []

for duration in outage_durations:

    result = run_experiment(duration)

    experiment_summary.append(result)


# ==================================================
# 9. 保存实验运行统计表
# ==================================================

summary_path = run_dir / "experiment_summary.csv"

with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Experiment",
        "Outage_Start_s",
        "Outage_End_s",
        "Duration_s",
        "Removed_GNSS_Count",
        "Last_GNSS_Before_s",
        "First_GNSS_After_s",
        "Actual_GNSS_Gap_s",
        "Navigation_Samples",
        "Runtime_s"
    ])

    writer.writerows(experiment_summary)


# ==================================================
# 10. 输出最终实验完成信息
# ==================================================

print("\n" + "=" * 65)
print("       GNSS信号中断实验全部完成")
print("=" * 65)

for row in experiment_summary:

    print(
        f"{row[0]:15s} | "
        f"删除观测：{row[4]:5d} | "
        f"导航数据：{row[8]:,} | "
        f"耗时：{row[9]:.2f} s"
    )

print("\n实验统计文件：")
print(summary_path)

print("\n所有实验结果保存至：")
print(run_dir)

print("=" * 65)
