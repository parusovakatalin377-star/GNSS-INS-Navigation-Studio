# -*- coding: utf-8 -*-
"""GNSS/INS：GNSS 量测噪声 R 敏感性实验。
仅改变 GNSS 位置标准差，保持观测位置、IMU、Q、P0 不变。
运行：python -u run_r_sensitivity.py（只保存图片，不弹窗）
"""
from pathlib import Path
from datetime import datetime
import csv
import shutil
import subprocess
import time
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')  # 非交互绘图，不阻塞批处理
import matplotlib.pyplot as plt

SCALES = (0.1, 0.5, 1.0, 2.0, 10.0)
MAX_GAP = 0.02  # 与此前基准精度评价一致，单位 s


def load_nav(path, truth=False):
    """读取11列导航数据；仅对参考解允许重复时间戳去重。"""
    a = np.loadtxt(path, ndmin=2)
    if a.shape[1] != 11 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError(f'导航数据格式或数值异常：{path}')
    if np.ptp(a[:, 0]) != 0:
        raise ValueError(f'存在跨GPS周数据，本程序仅支持单周：{path}')
    dt = np.diff(a[:, 1])
    if np.any(dt < 0) or (not truth and np.any(dt == 0)):
        raise ValueError(f'时间戳异常：{path}')
    if truth:
        n = len(a)
        a = a[np.r_[True, dt > 0]]  # 保留同时间戳的第一条记录
        print(f'参考解原始 {n:,} 行，移除 {n-len(a):,} 行，保留 {len(a):,} 行')
    if len(a) < 2:
        raise ValueError(f'有效数据不足：{path}')
    return a


def blh_to_ecef(blh):
    """WGS84 纬度、经度（度）、椭球高（米）转地心地固坐标（米）。"""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2-f)
    b, l = np.deg2rad(blh[:, :2]).T
    h = blh[:, 2]
    n = a / np.sqrt(1-e2*np.sin(b)**2)
    return np.column_stack(((n+h)*np.cos(b)*np.cos(l),
                            (n+h)*np.cos(b)*np.sin(l),
                            (n*(1-e2)+h)*np.sin(b)))


def ecef_delta_to_ned(delta, blh):
    """把位置差投影到参考点处的北、东、地坐标轴。"""
    b, l = np.deg2rad(blh[:, :2]).T
    x, y, z = delta.T
    return np.column_stack((-np.sin(b)*np.cos(l)*x-np.sin(b)*np.sin(l)*y+np.cos(b)*z,
                            -np.sin(l)*x+np.cos(l)*y,
                            -np.cos(b)*np.cos(l)*x-np.cos(b)*np.sin(l)*y-np.sin(b)*z))


def interp(t, a, target):
    """将各列插值到统一参考时刻，调用前已经排除外推。"""
    return np.column_stack([np.interp(target, t, col) for col in a.T])


def rmse(a, axis=None):
    return np.sqrt(np.mean(a*a, axis=axis))


def scale_gnss(source, dest, scale):
    """只修改7列GNSS文件的第5~7列，原始位置和时间字符串不变。"""
    lines = source.read_text(encoding='utf-8-sig').splitlines()
    rows = [line.split() for line in lines if line.strip()]
    if len(rows) < 2 or any(len(row) != 7 for row in rows):
        raise ValueError('本实验要求官方7列 GNSS 位置文件，请检查数据格式')
    data = np.array(rows, dtype=float)
    if not np.isfinite(data).all() or np.any(data[:, 4:7] <= 0) or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError('GNSS 数值、标准差或时间戳异常')
    if scale == 1:
        shutil.copyfile(source, dest)  # 对照组逐字节保留原始数据
    else:
        for row in rows:
            row[4:7] = [format(float(x)*scale, '.17g') for x in row[4:7]]
        dest.write_text('\n'.join(' '.join(row) for row in rows)+'\n', encoding='utf-8')
    return len(rows)


def evaluate(nav, ref, ref_xyz):
    """统一参考时间轴，计算NED位置、速度、欧拉角误差。"""
    t, target = nav[:, 1], ref[:, 1]
    pos = interp(t, blh_to_ecef(nav[:, 2:5]), target)
    ned = ecef_delta_to_ned(pos-ref_xyz, ref[:, 2:5])
    vel = interp(t, nav[:, 5:8], target)-ref[:, 5:8]
    # 航向角跨0/360度时先展开再插值，再归一化角度差
    att = np.rad2deg(interp(t, np.unwrap(np.deg2rad(nav[:, 8:11]), axis=0), target))
    att = (att-ref[:, 8:11]+180) % 360-180
    return ned, vel, att


def main():
    root = Path(__file__).resolve().parents[1]
    project = root/'KF-GINS'
    dataset = project/'dataset'
    exe = project/'bin'/'Release'/'KF-GINS.exe'
    base = root/'results'/'baseline'
    paths = [exe, dataset/'GNSS-RTK.txt', dataset/'Leador-A15.txt', dataset/'truth.nav',
             base/'kf-gins.yaml', base/'KF_GINS_Navresult.nav']
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    # 每组约数百MB输出，提前检查磁盘空间
    if shutil.disk_usage(root).free < 3*1024**3:
        raise RuntimeError('剩余磁盘空间不足3 GiB，请先释放空间')
    run = root/'experiments'/'r_sensitivity'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True)
    print('本次实验目录：', run)
    config = yaml.safe_load((base/'kf-gins.yaml').read_text(encoding='utf-8-sig'))
    truth = load_nav(dataset/'truth.nav', truth=True)
    baseline = load_nav(base/'KF_GINS_Navresult.nav')
    t = baseline[:, 1]
    # 统一参考时间：全部实验必须具有相同的导航输出时间轴
    target = truth[:, 1]
    j = np.clip(np.searchsorted(t, target), 1, len(t)-1)
    mask = (target >= t[0]) & (target <= t[-1]) & ((t[j]-t[j-1]) <= MAX_GAP)
    ref = truth[mask]
    if len(ref) < 2:
        raise ValueError('导航结果与参考解没有足够的共同时间')
    ref_xyz = blh_to_ecef(ref[:, 2:5])
    elapsed_t = ref[:, 1]-ref[0, 1]
    print(f'统一评价时刻：{len(ref):,}，时间范围 {ref[0,1]:.3f} ~ {ref[-1,1]:.3f} s')
    # 保存基准精度，供重新运行的1倍对照组核对
    base_ned, _, _ = evaluate(baseline, ref, ref_xyz)
    base_h = float(rmse(np.linalg.norm(base_ned[:, :2], axis=1)))
    print(f'旧基准水平RMSE：{base_h:.6f} m')
    rows, curves = [], []
    # 仅为绘图降采样；所有精度统计使用完整共同时间轴
    step = max(1, len(ref)//30000)
    for scale in SCALES:
        name = f'R_{scale:g}'
        case = run/name
        out = case/'output'
        out.mkdir(parents=True)
        gnss = case/'GNSS-RTK.txt'
        n = scale_gnss(dataset/'GNSS-RTK.txt', gnss, scale)
        cfg = dict(config)
        cfg.update(imupath=(dataset/'Leador-A15.txt').as_posix(),
                   gnsspath=gnss.as_posix(), outputpath=out.as_posix())
        cfg_path = case/'config.yaml'
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        print(f'\n{name}: 标准差倍率={scale:g}，R倍率={scale**2:g}，GNSS观测={n:,}')
        start = time.perf_counter()
        # 将每次算法运行日志保存在对应实验目录，避免终端刷屏
        with (case/'run.log').open('w', encoding='utf-8') as log:
            subprocess.run([str(exe), str(cfg_path)], cwd=project, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        runtime = time.perf_counter()-start
        for fn in ('KF_GINS_Navresult.nav', 'KF_GINS_STD.txt', 'KF_GINS_IMU_ERR.txt'):
            if not (out/fn).is_file() or (out/fn).stat().st_size == 0:
                raise RuntimeError(f'输出缺失：{out/fn}，请检查 run.log')
        nav = load_nav(out/'KF_GINS_Navresult.nav')
        if len(nav) != len(t) or not np.allclose(nav[:, 1], t, rtol=0, atol=1e-6):
            raise ValueError(f'{name} 时间轴与旧基准不同，停止以避免不公平对比')
        ned, vel, att = evaluate(nav, ref, ref_xyz)
        h = np.linalg.norm(ned[:, :2], axis=1)
        d3 = np.linalg.norm(ned, axis=1)
        std = np.loadtxt(out/'KF_GINS_STD.txt', ndmin=2)
        if std.shape != (len(t), 22) or not np.isfinite(std).all() or not np.allclose(std[:, 0], t, rtol=0, atol=1e-6) or np.any(std[:, 1:4]<0):
            raise ValueError(f'{name} 标准差文件异常')
        # 水平标准差是协方差水平分量迹的平方根，不是真实误差
        sigma = np.linalg.norm(interp(t, std[:, 1:3], ref[:, 1]), axis=1)
        v = rmse(vel, axis=0)
        a = rmse(att, axis=0)
        row = dict(Case=name, STD_scale=scale, R_scale=scale**2,
                   Samples=len(ref), Horizontal_RMSE_m=float(rmse(h)),
                   Position_3D_RMSE_m=float(rmse(d3)), Horizontal_MAE_m=float(h.mean()),
                   Horizontal_P95_m=float(np.percentile(h, 95)), Horizontal_Max_m=float(h.max()),
                   North_RMSE_m=float(rmse(ned[:,0])), East_RMSE_m=float(rmse(ned[:,1])),
                   Down_RMSE_m=float(rmse(ned[:,2])), Velocity_N_RMSE_mps=v[0],
                   Velocity_E_RMSE_mps=v[1], Velocity_D_RMSE_mps=v[2], Roll_RMSE_deg=a[0],
                   Pitch_RMSE_deg=a[1], Yaw_RMSE_deg=a[2], Mean_Horizontal_STD_m=float(sigma.mean()),
                   Runtime_s=runtime)
        rows.append(row)
        curves.append((name, h[::step].copy(), sigma[::step].copy()))
        # 每完成一组就更新统计，方便中断后核查已完成实验
        with (run/'r_sensitivity_metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        print(f'水平 RMSE={row["Horizontal_RMSE_m"]:.6f} m，三维 RMSE={row["Position_3D_RMSE_m"]:.6f} m，最大水平误差={row["Horizontal_Max_m"]:.6f} m')
        if scale == 1:
            diff = abs(row['Horizontal_RMSE_m']-base_h)
            print(f'1倍对照组与旧基准的水平RMSE差：{diff:.9f} m')
            if diff > 1e-5:
                print('警告：对照组与旧基准不一致，请核查程序和配置版本')
    # 图1：各参数倍率下水平/三维RMSE、P95（对数横轴）
    fig, ax = plt.subplots(figsize=(9,5))
    for key, label in [('Horizontal_RMSE_m','Horizontal RMSE'), ('Position_3D_RMSE_m','3D RMSE'), ('Horizontal_P95_m','Horizontal P95')]:
        ax.plot(SCALES, [r[key] for r in rows], 'o-', label=label)
    ax.set_xscale('log'); ax.set_xticks(SCALES, labels=[f'{s:g}' for s in SCALES]); ax.set_xlabel('GNSS STD multiplier'); ax.set_ylabel('Error (m)'); ax.set_title('R sensitivity: accuracy metrics'); ax.grid(True, alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(run/'r_accuracy_comparison.png', dpi=200); plt.close(fig)
    # 图2、3：同一时间轴上的实际误差和估计不确定性
    for idx, fn, title, ylabel in [(1,'r_horizontal_error.png','R sensitivity: horizontal position error','Error (m)'), (2,'r_horizontal_std.png','R sensitivity: horizontal uncertainty','Estimated STD (m)')]:
        fig, ax = plt.subplots(figsize=(12,5))
        for curve in curves:
            ax.plot(elapsed_t[::step], curve[idx], label=curve[0], linewidth=.8, alpha=.8)
        ax.set_xlabel('Time (s)'); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(True, alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(run/fn, dpi=200); plt.close(fig)
    # 图4：三轴速度及姿态RMSE分别绘制在两个面板中（单位不同）
    fig, axes = plt.subplots(2, 1, figsize=(9,8), sharex=True)
    for ax, keys, labels, ylabel in [(axes[0], ['Velocity_N_RMSE_mps','Velocity_E_RMSE_mps','Velocity_D_RMSE_mps'], ['North','East','Down'], 'RMSE (m/s)'), (axes[1], ['Roll_RMSE_deg','Pitch_RMSE_deg','Yaw_RMSE_deg'], ['Roll','Pitch','Yaw'], 'RMSE (deg)')]:
        for key, label in zip(keys, labels):
            ax.plot(SCALES, [r[key] for r in rows], 'o-', label=label)
        ax.set_xscale('log'); ax.set_ylabel(ylabel); ax.grid(True, alpha=.3); ax.legend()
    axes[-1].set_xticks(SCALES, labels=[f'{s:g}' for s in SCALES]); axes[-1].set_xlabel('GNSS STD multiplier'); fig.suptitle('R sensitivity: velocity and attitude'); fig.tight_layout(); fig.savefig(run/'r_velocity_attitude.png', dpi=200); plt.close(fig)
    best = min(rows, key=lambda r:r['Horizontal_RMSE_m'])
    print(f'\n本数据集水平RMSE最小的已测试倍率：{best["STD_scale"]:g}（不代表其他数据集最优）')
    print('R敏感性实验完成，结果目录：', run)


if __name__ == '__main__':
    main()
