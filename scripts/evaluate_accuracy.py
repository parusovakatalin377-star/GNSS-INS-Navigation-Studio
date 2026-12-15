# -*- coding: utf-8 -*-
"""
项目名称：GNSS/INS 组合导航可视化系统
文件名称：evaluate_accuracy.py

主要功能：
1. 读取组合导航结果和官方参考真值
2. 根据GPS周内秒进行时间对齐
3. 实现WGS84坐标到ECEF、NED、ENU的转换
4. 计算位置、速度和姿态误差
5. 统计RMSE、MAE及最大绝对误差
6. 绘制并保存导航精度分析图片
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv


# ==================================================
# 1. 设置项目路径
# ==================================================

# 项目根目录 D:\GNSS_INS
root = Path(__file__).resolve().parents[1]

# 基准实验导航结果
nav_path = (
    root / "results" / "baseline"
    / "KF_GINS_Navresult.nav"
)

# 官方参考真值文件
truth_path = (
    root / "KF-GINS" / "dataset" / "truth.nav"
)

# 精度评价结果保存目录
output_dir = root / "results" / "accuracy"
output_dir.mkdir(parents=True, exist_ok=True)

# 实验图片保存目录
figure_dir = root / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. 定义数据读取函数
# ==================================================

def load_nav(path):
    """
    读取11列导航数据，并进行数据预处理。

    主要功能：
    1. 检查文件是否存在
    2. 检查数据格式
    3. 检查无效数据
    4. 检查时间戳顺序
    5. 对参考真值的重复时间戳进行去重
    """

    # 检查文件是否存在
    if not path.exists():
        raise FileNotFoundError(
            f"文件不存在：{path}"
        )

    # 读取原始导航数据
    data = np.loadtxt(path, ndmin=2)

    # 检查数据列数及行数
    if data.shape[1] != 11 or len(data) < 2:
        raise ValueError(
            f"导航文件格式异常：{path}"
        )

    # 检查数据是否包含NaN或无穷大
    if not np.isfinite(data).all():
        raise ValueError(
            f"数据存在无效数值：{path}"
        )

    # 记录原始数据数量
    original_count = len(data)

    # 提取GPS周内秒
    timestamps = data[:, 1]

    # 计算相邻时间戳之间的时间差
    dt = np.diff(timestamps)

    # 统计重复及倒序时间戳数量
    duplicate_count = np.sum(dt == 0)
    backward_count = np.sum(dt < 0)

    print(f"\n正在检查：{path.name}")
    print(f"原始数据量：{original_count:,}")
    print(f"重复时间戳：{duplicate_count:,}")
    print(f"倒序时间戳：{backward_count:,}")

    # 如果存在倒序时间戳，停止处理
    # 防止将不同时间段的数据错误拼接
    if backward_count > 0:

        indices = np.where(dt < 0)[0]

        print("倒序时间戳示例：")

        for i in indices[:5]:
            print(
                f"第{i + 1}行与第{i + 2}行："
                f"{timestamps[i]} -> "
                f"{timestamps[i + 1]}"
            )

        raise ValueError(
            f"存在倒序时间戳，需要进一步检查：{path}"
        )

    # 对参考真值中的重复时间戳进行处理
    if duplicate_count > 0:

        # 导航解算结果仍采用严格检查
        if path.name.lower() != "truth.nav":
            raise ValueError(
                f"导航结果存在重复时间戳：{path}"
            )

        # 保留每组相同时间戳的第一条记录
        # 不修改原始truth.nav文件
        keep = np.r_[True, dt > 0]

        data = data[keep]

        print(
            f"已移除重复记录："
            f"{original_count - len(data):,} 组"
        )

    # 再次检查处理后的时间戳
    if len(data) < 2:
        raise ValueError("有效数据不足")

    if np.any(np.diff(data[:, 1]) <= 0):
        raise ValueError(
            f"处理后仍存在时间戳异常：{path}"
        )

    # 输出处理后的数据规模
    print(f"读取成功：{path.name}")
    print(f"有效数据量：{len(data):,}")
    print(f"数据规模：{data.shape}")

    return data


# 读取导航结果
nav = load_nav(nav_path)

# 读取参考真值
truth = load_nav(truth_path)

# 第2列为GPS周内秒
t_nav = nav[:, 1]
t_truth = truth[:, 1]

print("\n导航结果时间范围：",
      t_nav[0], t_nav[-1])

print("参考真值时间范围：",
      t_truth[0], t_truth[-1])


# ==================================================
# 3. WGS84地理坐标转换为ECEF坐标
# ==================================================

def blh_to_ecef(blh):
    """
    将纬度、经度、椭球高转换为ECEF坐标。

    输入：
        blh[:, 0]：纬度，单位deg
        blh[:, 1]：经度，单位deg
        blh[:, 2]：椭球高，单位m

    输出：
        ECEF地心地固坐标X、Y、Z，单位m
    """

    # WGS84椭球长半轴
    a = 6378137.0

    # WGS84椭球扁率
    f = 1.0 / 298.257223563

    # 第一偏心率平方
    e2 = f * (2.0 - f)

    # 经纬度转换为弧度
    lat = np.deg2rad(blh[:, 0])
    lon = np.deg2rad(blh[:, 1])

    # 椭球高
    h = blh[:, 2]

    # 卯酉圈曲率半径
    N = a / np.sqrt(
        1.0 - e2 * np.sin(lat)**2
    )

    # 计算ECEF坐标
    x = (N + h) * np.cos(lat) * np.cos(lon)
    y = (N + h) * np.cos(lat) * np.sin(lon)
    z = (N * (1.0 - e2) + h) * np.sin(lat)

    return np.column_stack((x, y, z))


# 将两组数据转换到ECEF坐标系
nav_ecef = blh_to_ecef(nav[:, 2:5])
truth_ecef = blh_to_ecef(truth[:, 2:5])


# ==================================================
# 4. 导航数据时间对齐
# ==================================================

# 只选取两组数据共同覆盖的时间范围
# 不允许在数据范围之外进行外推
mask = (
    (t_truth >= t_nav[0])
    & (t_truth <= t_nav[-1])
)

# 检查导航结果是否存在较大的时间缺口
# 正常200Hz数据间隔约0.005秒
# 此处暂定允许的最大插值间隔为0.02秒
right = np.searchsorted(
    t_nav, t_truth, side="left"
)

right = np.clip(right, 1, len(t_nav) - 1)
left = right - 1

gap = t_nav[right] - t_nav[left]

mask &= gap <= 0.02

# 提取有效的参考真值及时间
ref = truth[mask]
time = t_truth[mask]
ref_ecef = truth_ecef[mask]

if len(time) < 2:
    raise ValueError("两组数据没有足够的共同时间")

# 转换为实验相对时间
relative_time = time - time[0]

print(f"\n成功对齐数据：{len(time):,} 组")


def interpolate(t_source, data, t_target):
    """
    对多列数据进行线性插值，
    将导航结果统一到参考真值的时间戳。
    """

    return np.column_stack([
        np.interp(t_target, t_source, data[:, i])
        for i in range(data.shape[1])
    ])


# 对ECEF位置进行时间插值
est_ecef = interpolate(
    t_nav, nav_ecef, time
)

# 对三轴速度进行时间插值
est_velocity = interpolate(
    t_nav, nav[:, 5:8], time
)

# 姿态角具有周期性，插值前进行角度展开
attitude_unwrapped = np.unwrap(
    np.deg2rad(nav[:, 8:11]),
    axis=0
)

est_attitude = np.rad2deg(
    interpolate(
        t_nav, attitude_unwrapped, time
    )
)


# ==================================================
# 5. 计算NED位置误差
# ==================================================

def ecef_delta_to_ned(delta, lat, lon):
    """
    将ECEF坐标差转换为局部NED坐标差。

    N：North 北向
    E：East  东向
    D：Down  地向

    lat、lon为参考位置的经纬度，单位deg。
    """

    lat = np.deg2rad(lat)
    lon = np.deg2rad(lon)

    dx = delta[:, 0]
    dy = delta[:, 1]
    dz = delta[:, 2]

    # 北向误差
    north = (
        -np.sin(lat) * np.cos(lon) * dx
        -np.sin(lat) * np.sin(lon) * dy
        +np.cos(lat) * dz
    )

    # 东向误差
    east = (
        -np.sin(lon) * dx
        +np.cos(lon) * dy
    )

    # 地向误差
    down = (
        -np.cos(lat) * np.cos(lon) * dx
        -np.cos(lat) * np.sin(lon) * dy
        -np.sin(lat) * dz
    )

    return np.column_stack((north, east, down))


# 计算估计位置与参考位置的ECEF坐标差
delta_ecef = est_ecef - ref_ecef

# 在每个参考位置的局部导航坐标系中计算误差
position_error = ecef_delta_to_ned(
    delta_ecef,
    ref[:, 2],
    ref[:, 3]
)

# 水平定位误差大小
horizontal_error = np.linalg.norm(
    position_error[:, :2], axis=1
)

# 三维定位误差大小
position_3d_error = np.linalg.norm(
    position_error, axis=1
)


# ==================================================
# 6. 计算速度与姿态误差
# ==================================================

# 三轴速度误差，单位m/s
velocity_error = est_velocity - ref[:, 5:8]

# 三轴欧拉角误差，单位deg
attitude_error = est_attitude - ref[:, 8:11]

# 将角度差限制到[-180°, 180°)范围
# 避免359°与1°被错误计算为相差358°
attitude_error = (
    (attitude_error + 180.0) % 360.0
) - 180.0


# ==================================================
# 7. 计算导航精度统计指标
# ==================================================

def calculate_metrics(error):
    """计算RMSE、MAE和最大绝对误差。"""

    rmse = np.sqrt(np.mean(error**2))
    mae = np.mean(np.abs(error))
    max_error = np.max(np.abs(error))

    return rmse, mae, max_error


# 保存所有指标
metrics = []

# NED三个方向的位置误差
for i, axis in enumerate(["North", "East", "Down"]):

    metrics.append([
        "Position_" + axis,
        "m",
        *calculate_metrics(position_error[:, i])
    ])

# 水平定位误差
metrics.append([
    "Position_Horizontal",
    "m",
    *calculate_metrics(horizontal_error)
])

# 三维定位误差
metrics.append([
    "Position_3D",
    "m",
    *calculate_metrics(position_3d_error)
])

# 三轴速度误差
for i, axis in enumerate(["North", "East", "Down"]):

    metrics.append([
        "Velocity_" + axis,
        "m/s",
        *calculate_metrics(velocity_error[:, i])
    ])

# 三轴姿态误差
for i, axis in enumerate(["Roll", "Pitch", "Yaw"]):

    metrics.append([
        "Attitude_" + axis,
        "deg",
        *calculate_metrics(attitude_error[:, i])
    ])


# ==================================================
# 8. 输出并保存精度统计结果
# ==================================================

print("\n" + "=" * 75)
print("GNSS/INS 导航精度评价结果")
print("=" * 75)

print(
    f"{'Metric':<25}"
    f"{'Unit':<8}"
    f"{'RMSE':>12}"
    f"{'MAE':>12}"
    f"{'MAX':>12}"
)

for name, unit, rmse, mae, max_err in metrics:

    print(
        f"{name:<25}"
        f"{unit:<8}"
        f"{rmse:>12.6f}"
        f"{mae:>12.6f}"
        f"{max_err:>12.6f}"
    )

# 将统计指标保存为CSV文件
csv_path = output_dir / "accuracy_metrics.csv"

with open(
    csv_path, "w", newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Metric", "Unit",
        "RMSE", "MAE", "MaxAbsError"
    ])

    writer.writerows(metrics)

print("\n精度统计文件保存成功：")
print(csv_path)


# ==================================================
# 9. 设置绘图参数
# ==================================================

plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 14

colors = ["royalblue", "darkorange", "seagreen"]

# 每隔10个数据点绘制一个点
# 仅用于减少绘图压力
# 精度计算仍使用全部对齐后的数据
step = 10


# ==================================================
# 10. 绘制导航轨迹与参考轨迹对比
# ==================================================

# 以参考真值的起点为统一坐标原点
origin = ref_ecef[0]
lat0 = ref[0, 2]
lon0 = ref[0, 3]

# 将参考轨迹和估计轨迹转换到同一个局部坐标系
ref_local = ecef_delta_to_ned(
    ref_ecef - origin, lat0, lon0
)

est_local = ecef_delta_to_ned(
    est_ecef - origin, lat0, lon0
)

fig, ax = plt.subplots(figsize=(10, 8))

# 绘制参考真值轨迹
ax.plot(
    ref_local[::step, 1],
    ref_local[::step, 0],
    color="black",
    linewidth=2,
    label="Reference"
)

# 绘制组合导航轨迹
ax.plot(
    est_local[::step, 1],
    est_local[::step, 0],
    color="royalblue",
    linestyle="--",
    linewidth=1.2,
    label="GNSS/INS"
)

ax.set_title("Navigation Trajectory Comparison")
ax.set_xlabel("East (m)")
ax.set_ylabel("North (m)")
ax.set_aspect("equal", adjustable="box")
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    figure_dir / "trajectory_comparison.png",
    dpi=300, bbox_inches="tight"
)


# ==================================================
# 11. 定义三轴误差绘图函数
# ==================================================

def plot_error(error, labels, unit,
               title, filename):
    """分别绘制三个方向的误差时间序列。"""

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 9),
        sharex=True
    )

    for i in range(3):

        axes[i].plot(
            relative_time[::step],
            error[::step, i],
            color=colors[i],
            linewidth=0.9
        )

        # 零误差参考线
        axes[i].axhline(
            0, color="black",
            linestyle="--",
            linewidth=0.8
        )

        # 计算当前方向RMSE
        rmse = np.sqrt(
            np.mean(error[:, i]**2)
        )

        axes[i].set_ylabel(
            f"{labels[i]} ({unit})"
        )

        axes[i].set_title(
            f"{labels[i]} RMSE = "
            f"{rmse:.6f} {unit}"
        )

        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)
    fig.tight_layout()

    fig.savefig(
        figure_dir / filename,
        dpi=300, bbox_inches="tight"
    )

    print(f"图片保存成功：{filename}")


# ==================================================
# 12. 绘制位置误差
# ==================================================

plot_error(
    position_error,
    ["North", "East", "Down"],
    "m",
    "GNSS/INS Position Error",
    "position_error.png"
)


# ==================================================
# 13. 绘制速度误差
# ==================================================

plot_error(
    velocity_error,
    ["North", "East", "Down"],
    "m/s",
    "GNSS/INS Velocity Error",
    "velocity_error.png"
)


# ==================================================
# 14. 绘制姿态误差
# ==================================================

plot_error(
    attitude_error,
    ["Roll", "Pitch", "Yaw"],
    "deg",
    "GNSS/INS Attitude Error",
    "attitude_error.png"
)


# ==================================================
# 15. 绘制水平定位误差
# ==================================================

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    relative_time[::step],
    horizontal_error[::step],
    color="royalblue",
    linewidth=1,
    label="Horizontal Position Error"
)

horizontal_rmse = np.sqrt(
    np.mean(horizontal_error**2)
)

# 添加全程水平RMSE参考线
ax.axhline(
    horizontal_rmse,
    color="red",
    linestyle="--",
    label=f"RMSE = {horizontal_rmse:.4f} m"
)

ax.set_xlabel("Time (s)")
ax.set_ylabel("Horizontal Error (m)")
ax.set_title("Horizontal Position Error")
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    figure_dir / "horizontal_error.png",
    dpi=300, bbox_inches="tight"
)

print("图片保存成功：horizontal_error.png")


# ==================================================
# 16. 输出最终结果
# ==================================================

print("\n" + "=" * 55)
print("导航精度评价完成")
print("=" * 55)

print(f"有效对齐数据：{len(time):,} 组")
print(f"评价时长：{relative_time[-1]:.2f} s")

print(f"水平定位RMSE：{horizontal_rmse:.6f} m")

print(
    "三维定位RMSE："
    f"{np.sqrt(np.mean(position_3d_error**2)):.6f} m"
)

print("图片保存目录：", figure_dir)
print("统计保存目录：", output_dir)

# 显示所有实验图片
plt.show()
