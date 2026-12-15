# GNSS-INS-Navigation-Studio

基于武汉大学 i2Nav 团队 KF-GINS 的 GNSS/INS 组合导航实验与可视化工作台。

**Version: v0.1 (development preview)** | Windows | C++ / Python / PySide6

## 项目概述 / Overview

This project extends the open-source KF-GINS workflow with automated experiments,
time alignment, navigation accuracy evaluation and a desktop visualization prototype.
The original 21-state error-state EKF belongs to the upstream project, not this extension.

## 已完成与开发中 / Status

| Module | Status |
| --- | --- |
| Windows KF-GINS reproduction | Completed |
| Trajectory and navigation-state analysis | Completed |
| GNSS outage simulation | Completed; outage-boundary metrics require review |
| R, Q and P0 sensitivity analysis | Completed |
| Q/R joint parameter sweep | Pending final verification |
| NIS gating and adaptive EKF | Experimental code; build and performance not verified |
| PySide6 desktop workbench | Prototype launched; full workflow not verified |

## 实验结果 / Selected results

Results reported from the official vehicle dataset, relative to its provided reference solution.
These are single-dataset results, not independent absolute-accuracy claims.

| Metric | Result |
| --- | ---: |
| Navigation records | 672,923 |
| Nominal output frequency | 200 Hz |
| Estimated horizontal travel distance | 28.025 km |
| Baseline horizontal RMSE | 1.2324 cm |
| VRW 10x horizontal RMSE | 0.9925 cm |
| VRW 2x 3D RMSE | 1.4176 cm |

The above tuning results use different parameter settings; they are not cumulative improvements.
See `benchmarks/` for copied statistics where available.

## 目录 / Structure

- `scripts/`: experiment and evaluation scripts.
- `GNSS_INS_suite/`: advanced experiment and GUI development source.
- `figures/`: selected plots.
- `benchmarks/`: selected CSV summaries.

### 2D trajectory

![2D trajectory](figures/baseline/trajectory_2d.png)

### 3D trajectory

![3D trajectory](figures/baseline/trajectory_3d.png)

## 复现 / Reproduction

Raw datasets, full navigation outputs, executables and build caches are intentionally excluded.
Use Windows with Python 3.12, Git, CMake and Visual Studio 2022 (C++ desktop workload).
Clone the upstream project into the repository root and use the recorded commit:

```powershell
git clone https://github.com/i2Nav-WHU/KF-GINS.git
 git -C KF-GINS checkout 8291a93e49de513fe9d21f819500d39082ded611
 python -m pip install -r requirements.txt
```

Build KF-GINS according to the upstream instructions. Legacy scripts may contain absolute
paths to `D:/GNSS_INS` and expect baseline outputs in `results/baseline`; review and adjust
these paths and prepare baseline outputs before running them. This release is a development
snapshot, not a fully portable distribution. The advanced suite may still fail to compile.

## 来源与许可 / Attribution and license

Upstream: https://github.com/i2Nav-WHU/KF-GINS (i2Nav Group, Wuhan University).
Recorded local upstream commit: `8291a93e49de513fe9d21f819500d39082ded611`.
The upstream code is licensed under GPLv3. Its original copyright and license notices
must be retained. The copied LICENSE is the upstream GPL text; the publisher must review
rights and approve GPLv3 distribution of the contributed extension before making it public.
Any separately licensed third-party materials remain subject to their original licenses.
