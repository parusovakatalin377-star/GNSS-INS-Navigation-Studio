# -*- coding: utf-8 -*-
"""
项目名称：GNSS/INS 组合导航可视化系统
文件名称：plot_navigation.py

主要功能：
1. 绘制车辆三轴速度及水平速度
2. 绘制车辆三轴姿态角
3. 分析陀螺仪与加速度计零偏估计
4. 分析 IMU 比例因子误差估计
5. 绘制导航状态估计标准差
6. 自动保存实验图像
"""

# ==================================================
# 1. 导入第三方库
# ==================================================

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ==================================================
# 2. 设置文件路径
# ==================================================

# 获取项目根目录 D:\GNSS_INS
root = Path(__file__).resolve().parents[1]

# 基准实验数据目录
data_dir = root / "results" / "baseline"

# 图片保存目录
figure_dir = root / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)

# 三个组合导航结果文件
nav_path = data_dir / "KF_GINS_Navresult.nav"
imu_path = data_dir / "KF_GINS_IMU_ERR.txt"
std_path = data_dir / "KF_GINS_STD.txt"


# ==================================================
# 3. 定义数据读取函数
# ==================================================

def load_data(path, columns):
    """读取导航文件，并检查数据是否有效。"""

    # 检查文件是否存在
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")

    # 读取文本数据
    data = np.loadtxt(path, ndmin=2)

    # 检查数据列数是否符合要求
    if data.shape[1] != columns:
        raise ValueError(f"数据列数异常：{path.name}")

    # 检查是否存在无效数据
    if len(data) < 2 or not np.isfinite(data).all():
        raise ValueError(f"数据无效：{path.name}")

    print(f"读取成功：{path.name}")
    print(f"数据规模：{data.shape}")

    return data


# 读取三个实验结果文件
nav = load_data(nav_path, 11)
imu = load_data(imu_path, 13)
std = load_data(std_path, 22)


# ==================================================
# 4. 提取时间信息
# ==================================================

# 统一使用导航结果的初始时刻作为时间原点
start_time = nav[0, 1]

# 导航数据的时间位于第2列
time_nav = nav[:, 1] - start_time

# IMU误差和标准差文件的时间位于第1列
time_imu = imu[:, 0] - start_time
time_std = std[:, 0] - start_time

# 实验数据为200Hz，数据量较大。
# 绘图时每隔10个数据点取一个点，
# 即以约20Hz的频率进行图像展示。
# 原始数据仍完整保留，不影响后续精度计算。
step = 10


# ==================================================
# 5. 设置绘图参数
# ==================================================

plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12

# 三条曲线分别采用不同颜色
colors = ["royalblue", "darkorange", "seagreen"]

# 使用英文图例，避免中文字体乱码


# ==================================================
# 6. 定义通用三轴曲线绘图函数
# ==================================================

def plot_three_axes(time, data, labels,
                    ylabel, title, filename):
    """
    绘制三个方向的数据变化曲线。

    time：时间数组
    data：包含三列数据的二维数组
    labels：三条曲线的名称
    ylabel：纵坐标名称和单位
    title：图像标题
    filename：图片保存名称
    """

    # 创建绘图窗口
    fig, ax = plt.subplots(figsize=(12, 6))

    # 循环绘制三个方向的数据
    for i in range(3):
        ax.plot(
            time[::step],
            data[::step, i],
            color=colors[i],
            linewidth=1.0,
            label=labels[i]
        )

    # 设置标题和坐标轴名称
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)

    # 设置网格及图例
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # 自动调整布局
    fig.tight_layout()

    # 保存高清PNG图片
    fig.savefig(
        figure_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"图片保存成功：{filename}")


# ==================================================
# 7. 绘制三轴速度曲线
# ==================================================

# nav文件第6、7、8列分别为：
# 北向速度、东向速度、地向速度，单位 m/s
velocity = nav[:, 5:8]

plot_three_axes(
    time_nav,
    velocity,
    ["North", "East", "Down"],
    "Velocity (m/s)",
    "GNSS/INS Velocity Estimation",
    "velocity.png"
)


# ==================================================
# 8. 绘制车辆水平行驶速度
# ==================================================

# 提取北向速度和东向速度
vn = nav[:, 5]
ve = nav[:, 6]

# 水平速度由北向和东向速度合成
# v = sqrt(vn^2 + ve^2)
speed = np.sqrt(vn**2 + ve**2)

# 将速度单位由m/s转换为km/h
speed_kmh = speed * 3.6

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    time_nav[::step],
    speed_kmh[::step],
    color="royalblue",
    linewidth=1.0,
    label="Horizontal Speed"
)

ax.set_title("Vehicle Horizontal Speed")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Speed (km/h)")
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    figure_dir / "speed.png",
    dpi=300,
    bbox_inches="tight"
)

print("图片保存成功：speed.png")


# ==================================================
# 9. 绘制三轴姿态角曲线
# ==================================================

# nav文件第9、10、11列分别为：
# 横滚角Roll、俯仰角Pitch、航向角Yaw
# 单位均为度(deg)

attitude = nav[:, 8:11]

# 姿态角的变化范围不同，因此分别绘制，
# 防止航向角变化过大而掩盖横滚角和俯仰角。
fig, axes = plt.subplots(
    3, 1, figsize=(12, 10), sharex=True
)

attitude_labels = ["Roll", "Pitch", "Yaw"]

for i in range(3):

    axes[i].plot(
        time_nav[::step],
        attitude[::step, i],
        color=colors[i],
        linewidth=1.0
    )

    axes[i].set_ylabel(
        f"{attitude_labels[i]} (deg)"
    )

    axes[i].grid(True, alpha=0.3)

axes[0].set_title("GNSS/INS Attitude Estimation")
axes[-1].set_xlabel("Time (s)")

fig.tight_layout()

fig.savefig(
    figure_dir / "attitude.png",
    dpi=300,
    bbox_inches="tight"
)

print("图片保存成功：attitude.png")


# ==================================================
# 10. 绘制陀螺仪零偏估计曲线
# ==================================================

# IMU误差文件第2~4列为陀螺仪三轴零偏
# 单位：deg/h（度/小时）
gyro_bias = imu[:, 1:4]

plot_three_axes(
    time_imu,
    gyro_bias,
    ["X", "Y", "Z"],
    "Gyroscope Bias (deg/h)",
    "Gyroscope Bias Estimation",
    "gyro_bias.png"
)


# ==================================================
# 11. 绘制加速度计零偏估计曲线
# ==================================================

# IMU误差文件第5~7列为加速度计三轴零偏
# 单位：mGal
# 1 mGal = 0.00001 m/s^2
acc_bias = imu[:, 4:7]

plot_three_axes(
    time_imu,
    acc_bias,
    ["X", "Y", "Z"],
    "Accelerometer Bias (mGal)",
    "Accelerometer Bias Estimation",
    "acc_bias.png"
)


# ==================================================
# 12. 绘制IMU比例因子误差估计
# ==================================================

# 第8~10列：陀螺仪比例因子误差
# 第11~13列：加速度计比例因子误差
# 单位：ppm（百万分之一）

gyro_scale = imu[:, 7:10]
acc_scale = imu[:, 10:13]

fig, axes = plt.subplots(
    2, 1, figsize=(12, 8), sharex=True
)

for i in range(3):

    # 陀螺仪比例因子曲线
    axes[0].plot(
        time_imu[::step],
        gyro_scale[::step, i],
        color=colors[i],
        label=["X", "Y", "Z"][i]
    )

    # 加速度计比例因子曲线
    axes[1].plot(
        time_imu[::step],
        acc_scale[::step, i],
        color=colors[i],
        label=["X", "Y", "Z"][i]
    )

axes[0].set_title("Gyroscope Scale Factor")
axes[0].set_ylabel("Scale Error (ppm)")

axes[1].set_title("Accelerometer Scale Factor")
axes[1].set_ylabel("Scale Error (ppm)")
axes[1].set_xlabel("Time (s)")

for ax in axes:
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.tight_layout()

fig.savefig(
    figure_dir / "imu_scale.png",
    dpi=300,
    bbox_inches="tight"
)

print("图片保存成功：imu_scale.png")


# ==================================================
# 13. 绘制导航状态估计标准差
# ==================================================

# 标准差文件第2~4列为位置标准差，单位m
position_std = std[:, 1:4]

# 第5~7列为速度标准差，单位m/s
velocity_std = std[:, 4:7]

# 第8~10列为姿态误差状态标准差，单位deg
attitude_std = std[:, 7:10]

# 创建三个子图，分别展示三个状态类型
fig, axes = plt.subplots(
    3, 1, figsize=(12, 10), sharex=True
)

groups = [
    position_std,
    velocity_std,
    attitude_std
]

titles = [
    "Position Standard Deviation",
    "Velocity Standard Deviation",
    "Attitude Error-State Standard Deviation"
]

units = ["STD (m)", "STD (m/s)", "STD (deg)"]

labels = ["North", "East", "Down"]

for j in range(3):

    for i in range(3):

        axes[j].plot(
            time_std[::step],
            groups[j][::step, i],
            color=colors[i],
            linewidth=1.0,
            label=labels[i]
        )

    axes[j].set_title(titles[j])
    axes[j].set_ylabel(units[j])
    axes[j].grid(True, alpha=0.3)
    axes[j].legend()

axes[-1].set_xlabel("Time (s)")

fig.tight_layout()

fig.savefig(
    figure_dir / "navigation_std.png",
    dpi=300,
    bbox_inches="tight"
)

print("图片保存成功：navigation_std.png")


# ==================================================
# 14. 输出实验统计信息
# ==================================================

# 注意：统计时使用完整数据，而不是降采样数据
print("\n" + "=" * 55)
print("         GNSS/INS 导航状态统计结果")
print("=" * 55)

print(f"最大水平速度：{np.max(speed_kmh):.2f} km/h")
print(f"平均水平速度：{np.mean(speed_kmh):.2f} km/h")

print("\n最终位置估计标准差：")
print(f"北向：{position_std[-1, 0]:.6f} m")
print(f"东向：{position_std[-1, 1]:.6f} m")
print(f"地向：{position_std[-1, 2]:.6f} m")

print("\n最终陀螺仪零偏估计：")
print(gyro_bias[-1])

print("\n最终加速度计零偏估计：")
print(acc_bias[-1])

print("\n所有图片保存至：")
print(figure_dir)

print("=" * 55)


# ==================================================
# 15. 显示所有实验图片
# ==================================================

plt.show()
