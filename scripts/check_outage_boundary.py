# -*- coding: utf-8 -*-
"""
功能：检查30秒GNSS失锁实验的恢复边界。
直接读取原始导航输出，分析恢复前后的位置误差。
不会修改任何实验数据。
"""

import numpy as np
from pathlib import Path

# 复用之前编写的坐标转换函数
from evaluate_outage_v2 import (
    blh_to_ecef,
    ecef_delta_to_ned,
    load_data
)

# 1. 设置项目路径
root = Path(__file__).resolve().parents[1]

run_dir = (
    root / "experiments" / "gnss_outage"
    / "20261214_220252_660567"
)

# 30秒失锁实验的导航结果
nav_path = (
    run_dir / "outage_30s" / "output"
    / "KF_GINS_Navresult.nav"
)

# 官方参考真值
truth_path = (
    root / "KF-GINS" / "dataset" / "truth.nav"
)

# 2. 读取导航结果与参考真值
nav = load_data(nav_path, 11, 1)

truth = load_data(
    truth_path, 11, 1,
    allow_duplicates=True
)

# 3. 设置GNSS恢复观测时刻
recovery_time = 456530.0

# 提取恢复前后各0.05秒的原始导航记录
mask = (
    (nav[:, 1] >= recovery_time - 0.05)
    & (nav[:, 1] <= recovery_time + 0.05)
)

nav = nav[mask]

# 提取导航时间戳
t = nav[:, 1]

# 4. 将位置转换为ECEF坐标
nav_xyz = blh_to_ecef(nav[:, 2:5])
truth_xyz = blh_to_ecef(truth[:, 2:5])

# 5. 将参考真值插值到原始导航输出时刻
# 注意：这次不对导航结果本身进行插值
ref_xyz = np.column_stack([
    np.interp(t, truth[:, 1], truth_xyz[:, i])
    for i in range(3)
])

# 获取对应时刻的参考经纬度
lat = np.interp(t, truth[:, 1], truth[:, 2])
lon = np.interp(t, truth[:, 1], truth[:, 3])

# 6. 计算NED坐标下的位置误差
ned = ecef_delta_to_ned(
    nav_xyz - ref_xyz, lat, lon
)

# 计算水平定位误差
horizontal_error = np.linalg.norm(
    ned[:, :2], axis=1
)

# 7. 输出恢复前后的误差
print("\n===== GNSS恢复边界检查 =====")

print("GPS Time(s)       Relative(ms)    Error(m)")

for timestamp, error in zip(t, horizontal_error):

    relative_ms = (
        timestamp - recovery_time
    ) * 1000

    print(
        f"{timestamp:.6f}    "
        f"{relative_ms:10.3f}    "
        f"{error:.6f}"
    )
