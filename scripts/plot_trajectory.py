# -*- coding: utf-8 -*-
"""
项目名称：GNSS/INS 组合导航可视化系统
文件名称：plot_trajectory.py

主要功能：
1. 读取 KF-GINS 组合导航解算结果
2. 提取时间、纬度、经度和高程数据
3. 将地理坐标转换为局部平面坐标
4. 绘制二维车辆运动轨迹
5. 绘制三维车辆运动轨迹
6. 保存实验图像并输出实验统计信息
"""

# ==================================================
# 1. 导入第三方库
# ==================================================

# NumPy：用于数值计算、数组处理和坐标转换
import numpy as np

# Matplotlib：用于绘制二维和三维图像
import matplotlib.pyplot as plt

# Path：用于管理文件路径和目录
from pathlib import Path


# ==================================================
# 2. 设置项目路径
# ==================================================

# __file__ 表示当前 Python 文件的路径
# resolve() 获取文件的绝对路径
# parents[1] 获取当前文件的上两级目录
# 即项目根目录 D:\GNSS_INS
root = Path(__file__).resolve().parents[1]

# 设置组合导航结果文件的读取路径
data_path = (
    root / "results" / "baseline"
    / "KF_GINS_Navresult.nav"
)

# 设置实验图片的保存目录
figure_dir = root / "figures"

# 如果图片目录不存在，则自动创建
# exist_ok=True 表示目录已经存在时不报错
figure_dir.mkdir(parents=True, exist_ok=True)

# 检查导航结果文件是否存在
if not data_path.exists():
    raise FileNotFoundError(
        f"未找到导航结果文件：{data_path}"
    )

print("正在读取组合导航结果...")
print("数据文件：", data_path)


# ==================================================
# 3. 读取组合导航结果
# ==================================================

# 使用 NumPy 读取文本格式的导航数据
# ndmin=2 保证读取结果为二维数组
nav = np.loadtxt(data_path, ndmin=2)

# KF-GINS 导航结果共包含 11 列数据
#
# Python索引    数据含义              单位
# --------------------------------------------------
# nav[:, 0]    GPS周编号字段
# nav[:, 1]    GPS周内秒             s
# nav[:, 2]    纬度                  deg
# nav[:, 3]    经度                  deg
# nav[:, 4]    高程                  m
# nav[:, 5]    北向速度              m/s
# nav[:, 6]    东向速度              m/s
# nav[:, 7]    地向速度              m/s
# nav[:, 8]    横滚角 Roll           deg
# nav[:, 9]    俯仰角 Pitch          deg
# nav[:, 10]   航向角 Yaw            deg

# 检查数据格式，避免读取错误的文件
if nav.shape[1] != 11 or len(nav) < 2:
    raise ValueError("导航数据格式异常，请检查输入文件")

# 检查数据中是否包含无效数值
if not np.isfinite(nav).all():
    raise ValueError("导航数据中存在 NaN 或无穷大")

# 输出数据规模
print("数据行数：", nav.shape[0])
print("数据列数：", nav.shape[1])


# ==================================================
# 4. 提取导航状态数据
# ==================================================

# [:, 1] 表示提取所有行的第2列数据
time = nav[:, 1]

# 提取纬度和经度
latitude = nav[:, 2]
longitude = nav[:, 3]

# 提取车辆高程
altitude = nav[:, 4]

# 将经纬度由角度转换为弧度
# 因为 NumPy 的三角函数使用弧度作为输入
lat = np.deg2rad(latitude)
lon = np.deg2rad(longitude)

# 将 GPS 周内秒转换为相对时间
# 使实验时间从 0 秒开始
relative_time = time - time[0]


# ==================================================
# 5. 地理坐标转换为局部坐标
# ==================================================

# KF-GINS 输出的是经度、纬度和高程
# 经纬度的单位为角度，不方便直接表示实际距离
#
# 因此，以车辆起始位置为坐标原点，
# 将经纬度近似转换为局部 ENU 坐标：
#
# E：East，东向
# N：North，北向
# U：Up，天向（向上）
#
# 转换后的位置单位均为米

# WGS84 地球椭球长半轴，单位：m
R = 6378137.0

# 起始位置的纬度、经度和高程
lat0 = lat[0]
lon0 = lon[0]
alt0 = altitude[0]

# 北向相对位移
# 根据纬度变化近似计算南北方向的距离
north = R * (lat - lat0)

# 东向相对位移
# 经度方向的距离与当地纬度有关
# 因此需要乘以 cos(lat0)
east = R * np.cos(lat0) * (lon - lon0)

# 天向相对位移
# 当前高程减去初始高程
up = altitude - alt0

# 注意：
# 此处采用简化的局部坐标转换方法，
# 适合初步轨迹可视化。
# 后续高精度误差分析需要使用更严谨的
# WGS84、ECEF、ENU 坐标转换方法。


# ==================================================
# 6. 设置 Matplotlib 绘图参数
# ==================================================

# 设置图像字体大小
plt.rcParams["font.size"] = 11

# 设置标题字体大小
plt.rcParams["axes.titlesize"] = 14

# 设置坐标轴标签字体大小
plt.rcParams["axes.labelsize"] = 12

# 绘图中的标题使用英文，
# 避免 Windows 下 Matplotlib 中文字体显示乱码


# ==================================================
# 7. 绘制二维车辆运动轨迹
# ==================================================

# 创建画布，尺寸为 10×8 英寸
fig_2d, ax_2d = plt.subplots(figsize=(10, 8))

# 绘制车辆在水平面上的运动轨迹
# 横坐标：东向位移
# 纵坐标：北向位移
ax_2d.plot(
    east,
    north,
    color="royalblue",
    linewidth=1.2,
    label="GNSS/INS Trajectory"
)

# 使用绿色圆点标记车辆起始位置
ax_2d.scatter(
    east[0],
    north[0],
    color="green",
    s=80,
    zorder=5,
    label="Start"
)

# 使用红色圆点标记车辆结束位置
ax_2d.scatter(
    east[-1],
    north[-1],
    color="red",
    s=80,
    zorder=5,
    label="End"
)

# 设置横坐标名称
ax_2d.set_xlabel("East (m)")

# 设置纵坐标名称
ax_2d.set_ylabel("North (m)")

# 设置图像标题
ax_2d.set_title(
    "GNSS/INS Integrated Navigation Trajectory"
)

# 保证横纵坐标采用相同比例
# 防止车辆实际行驶路线被拉伸或压缩
ax_2d.set_aspect("equal", adjustable="box")

# 显示网格线
# alpha 表示透明度
ax_2d.grid(True, alpha=0.3)

# 显示图例
ax_2d.legend(loc="best")

# 自动调整图像布局，防止文字被遮挡
fig_2d.tight_layout()

# 将二维轨迹图保存为 PNG 图片
# dpi=300 表示以较高分辨率保存
fig_2d.savefig(
    figure_dir / "trajectory_2d.png",
    dpi=300,
    bbox_inches="tight"
)

print("二维轨迹图保存成功！")


# ==================================================
# 8. 绘制三维车辆运动轨迹
# ==================================================

# 创建三维绘图画布
fig_3d = plt.figure(figsize=(10, 8))

# 创建三维坐标轴
# 111 表示一行一列中的第一个子图
# projection="3d" 表示采用三维坐标系
ax_3d = fig_3d.add_subplot(111, projection="3d")

# 绘制三维车辆运动轨迹
# X轴：东向位移
# Y轴：北向位移
# Z轴：天向位移
ax_3d.plot(
    east,
    north,
    up,
    color="royalblue",
    linewidth=1.0,
    label="GNSS/INS Trajectory"
)

# 标记三维轨迹起点
ax_3d.scatter(
    east[0],
    north[0],
    up[0],
    color="green",
    s=60,
    label="Start"
)

# 标记三维轨迹终点
ax_3d.scatter(
    east[-1],
    north[-1],
    up[-1],
    color="red",
    s=60,
    label="End"
)

# 设置三维坐标轴名称
ax_3d.set_xlabel("East (m)")
ax_3d.set_ylabel("North (m)")
ax_3d.set_zlabel("Up (m)")

# 设置三维图像标题
ax_3d.set_title("3D GNSS/INS Navigation Trajectory")

# 设置三维图像观察角度
# elev：观察仰角
# azim：观察方位角
ax_3d.view_init(elev=30, azim=-60)

# 显示网格和图例
ax_3d.grid(True)
ax_3d.legend()

# 自动调整图像布局
fig_3d.tight_layout()

# 保存三维导航轨迹图
fig_3d.savefig(
    figure_dir / "trajectory_3d.png",
    dpi=300,
    bbox_inches="tight"
)

print("三维轨迹图保存成功！")


# ==================================================
# 9. 计算实验基本统计信息
# ==================================================

# 导航输出数据总量
sample_count = len(nav)

# 实验数据持续时间
duration = relative_time[-1]

# 计算平均导航输出频率
# 单位：Hz
frequency = (
    (sample_count - 1) / duration
    if duration > 0 else 0
)

# np.diff() 用于计算相邻数据之间的差值
# 即车辆相邻两个时刻的位置变化量
delta_east = np.diff(east)
delta_north = np.diff(north)
delta_up = np.diff(up)

# 计算相邻位置点之间的水平距离
horizontal_distance = np.sqrt(
    delta_east**2 + delta_north**2
)

# 累加所有相邻点之间的水平距离
# 得到估计的水平累计行驶距离
total_distance = np.sum(horizontal_distance)

# 计算相邻位置点之间的三维空间距离
spatial_distance = np.sqrt(
    delta_east**2
    + delta_north**2
    + delta_up**2
)

# 得到估计的三维累计行驶距离
total_spatial_distance = np.sum(spatial_distance)

# 计算最大与最小高程之间的差值
height_range = np.max(up) - np.min(up)


# ==================================================
# 10. 输出实验统计信息
# ==================================================

print("\n" + "=" * 55)
print("       GNSS/INS 组合导航实验统计结果")
print("=" * 55)

print(f"导航数据总量：{sample_count:,} 组")
print(f"实验持续时间：{duration:.2f} s")
print(f"实验持续时间：{duration / 60:.2f} min")
print(f"平均导航输出频率：{frequency:.2f} Hz")

print(f"估计水平行驶距离：{total_distance:.2f} m")
print(f"估计水平行驶距离：{total_distance / 1000:.3f} km")

print(f"估计三维行驶距离：{total_spatial_distance:.2f} m")
print(f"高程变化范围：{height_range:.2f} m")

print(f"起始纬度：{latitude[0]:.10f} deg")
print(f"起始经度：{longitude[0]:.10f} deg")

print(f"结束纬度：{latitude[-1]:.10f} deg")
print(f"结束经度：{longitude[-1]:.10f} deg")

print("图片保存目录：", figure_dir)
print("=" * 55)


# ==================================================
# 11. 显示绘图窗口
# ==================================================

# 在屏幕上显示已绘制的二维和三维轨迹
# 关闭所有绘图窗口后，程序才会结束
plt.show()
