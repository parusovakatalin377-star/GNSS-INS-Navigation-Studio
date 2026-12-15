# -*- coding: utf-8 -*-
"""KF-GINS：ARW 与 VRW 单因素过程噪声敏感性实验。
运行 python -u run_q_sensitivity.py，默认保存全部九组输出，不弹窗。
原始数据、旧基准、R 实验均不修改。只调整 YAML 噪声模型。
"""
from pathlib import Path
from datetime import datetime
from copy import deepcopy
import csv
import shutil
import subprocess
import time
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCALES = (0.1, 0.5, 1.0, 2.0, 10.0)
MAX_GAP = 0.02  # 与 R 实验保持一致，单位 s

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


def make_config(base, arw_scale, vrw_scale):
    """深拷贝配置，避免嵌套字典被上一组实验修改。"""
    cfg = deepcopy(base)
    for key, scale in [('arw', arw_scale), ('vrw', vrw_scale)]:
        values = np.asarray(base['imunoise'][key], dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f'IMU 噪声参数异常：{key}')
        cfg['imunoise'][key] = (values * scale).tolist()
    return cfg


def save_csv(path, rows):
    """每组完成后立即更新统计文件，方便检查中断前的成果。"""
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parents[1]
    project = root / 'KF-GINS'
    dataset = project / 'dataset'
    base = root / 'results' / 'baseline'
    exe = project / 'bin' / 'Release' / 'KF-GINS.exe'
    files = ['KF_GINS_Navresult.nav', 'KF_GINS_STD.txt', 'KF_GINS_IMU_ERR.txt']
    for path in [exe, dataset/'GNSS-RTK.txt', dataset/'Leador-A15.txt',
                 dataset/'truth.nav', base/'kf-gins.yaml', base/files[0]]:
        if not path.is_file():
            raise FileNotFoundError(path)
    # 一次保存九组完整输出；按已有基准文件估算磁盘空间。
    size = sum((base/f).stat().st_size for f in files if (base/f).is_file())
    need = max(6*1024**3, int(size*9*1.25 + 512*1024**2))
    if shutil.disk_usage(root).free < need:
        raise RuntimeError(f'磁盘空间不足，建议至少保留 {need/1024**3:.1f} GiB')
    config = yaml.safe_load((base/'kf-gins.yaml').read_text(encoding='utf-8-sig'))
    make_config(config, 1, 1)  # 预检配置字段
    print('原始 ARW:', config['imunoise']['arw'])
    print('原始 VRW:', config['imunoise']['vrw'])
    run = root/'experiments'/'q_sensitivity'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True, exist_ok=False)
    print('实验目录：', run)

    # 复用 R 实验的参考解去重、统一时间轴和 WGS84 评价逻辑。
    truth = load_nav(dataset/'truth.nav', truth=True)
    baseline = load_nav(base/files[0])
    t = baseline[:,1]
    target = truth[:,1]
    j = np.clip(np.searchsorted(t, target), 1, len(t)-1)
    mask = (target >= t[0]) & (target <= t[-1]) & ((t[j]-t[j-1]) <= MAX_GAP)
    ref = truth[mask]
    if len(ref) < 2:
        raise ValueError('共同参考时间不足')
    ref_xyz = blh_to_ecef(ref[:,2:5])
    elapsed = ref[:,1]-ref[0,1]
    old_ned, _, _ = evaluate(baseline, ref, ref_xyz)
    old_rmse = float(rmse(np.linalg.norm(old_ned[:,:2], axis=1)))
    print(f'共同评价样本：{len(ref):,}，旧基准水平 RMSE：{old_rmse:.9f} m')
    del truth, baseline, old_ned
    cases = [('Baseline', 1., 1.)]
    cases += [(f'ARW_{s:g}', s, 1.) for s in SCALES if s != 1]
    cases += [(f'VRW_{s:g}', 1., s) for s in SCALES if s != 1]
    rows, curves = [], {}
    step = max(1, len(ref)//30000)  # 仅绘图降采样，统计仍用全部样本

    for name, a_scale, v_scale in cases:
        case = run/name
        out = case/'output'
        out.mkdir(parents=True)
        cfg = make_config(config, a_scale, v_scale)
        # 每组使用同一份未修改的 GNSS、IMU 数据。
        cfg.update(imupath=(dataset/'Leador-A15.txt').as_posix(),
                   gnsspath=(dataset/'GNSS-RTK.txt').as_posix(), outputpath=out.as_posix())
        cfg_path = case/'config.yaml'
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        print(f'\n{name}: ARW={cfg["imunoise"]["arw"]}, VRW={cfg["imunoise"]["vrw"]}')
        start = time.perf_counter()
        # Python 调用 C++，并保存每组运行日志。
        with (case/'run.log').open('w', encoding='utf-8') as log:
            subprocess.run([str(exe), str(cfg_path)], cwd=project, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        runtime = time.perf_counter()-start
        for fn in files:
            if not (out/fn).is_file() or (out/fn).stat().st_size == 0:
                raise RuntimeError(f'缺少输出：{out/fn}，请检查 run.log')
        nav = load_nav(out/files[0])
        if len(nav) != len(t) or not np.allclose(nav[:,1], t, rtol=0, atol=1e-6):
            raise ValueError(f'{name} 时间轴不一致，停止比较')
        ned, vel, att = evaluate(nav, ref, ref_xyz)
        h = np.linalg.norm(ned[:,:2], axis=1)
        d3 = np.linalg.norm(ned, axis=1)
        std = np.loadtxt(out/files[1], ndmin=2)
        if (std.shape != (len(t),22) or not np.isfinite(std).all()
                or not np.allclose(std[:,0], t, rtol=0, atol=1e-6) or np.any(std[:,1:]<0)):
            raise ValueError(f'{name} 标准差文件异常')
        sigma = np.linalg.norm(interp(t, std[:,1:3], ref[:,1]), axis=1)
        v, a, pos = rmse(vel, axis=0), rmse(att, axis=0), rmse(ned, axis=0)
        row = dict(Case=name, ARW_scale=a_scale, VRW_scale=v_scale,
                   ARW_Qc_scale=a_scale**2, VRW_Qc_scale=v_scale**2, Samples=len(ref),
                   Horizontal_RMSE_m=float(rmse(h)), Position_3D_RMSE_m=float(rmse(d3)),
                   Horizontal_MAE_m=float(h.mean()), Horizontal_P95_m=float(np.percentile(h,95)),
                   Horizontal_Max_m=float(h.max()), North_RMSE_m=pos[0], East_RMSE_m=pos[1],
                   Down_RMSE_m=pos[2], Velocity_N_RMSE_mps=v[0], Velocity_E_RMSE_mps=v[1],
                   Velocity_D_RMSE_mps=v[2], Roll_RMSE_deg=a[0], Pitch_RMSE_deg=a[1],
                   Yaw_RMSE_deg=a[2], Mean_Horizontal_STD_m=float(sigma.mean()), Runtime_s=runtime)
        rows.append(row)
        curves[name] = (h[::step].copy(), sigma[::step].copy())
        save_csv(run/'q_sensitivity_metrics.csv', rows)
        print(f'水平 RMSE={row["Horizontal_RMSE_m"]:.6f} m，三维 RMSE={row["Position_3D_RMSE_m"]:.6f} m，最大水平误差={row["Horizontal_Max_m"]:.6f} m')
        if name == 'Baseline':
            diff = abs(row['Horizontal_RMSE_m']-old_rmse)
            print(f'新旧基准水平 RMSE 差：{diff:.9f} m')
            if diff > 1e-5:
                raise RuntimeError('基准未复现，请检查配置、数据和 EXE 版本，再继续实验')
        del nav, ned, vel, att, h, d3, std, sigma

    # 两个单因素系列分别绘图，1倍均引用同一个基准组。
    by_name = {r['Case']:r for r in rows}
    for group in ('ARW','VRW'):
        names = ['Baseline' if s == 1 else f'{group}_{s:g}' for s in SCALES]
        subset = [by_name[n] for n in names]
        prefix = group.lower()
        def save(fig, filename):
            fig.tight_layout()
            fig.savefig(run/filename, dpi=200)
            plt.close(fig)
        def scale_axis(ax):
            ax.set_xscale('log')
            ax.set_xticks(SCALES, labels=[f'{s:g}' for s in SCALES])
            ax.set_xlabel(f'{group} multiplier')
            ax.grid(True, alpha=.3)
            ax.legend()
        fig, ax = plt.subplots(figsize=(9,5))
        for key,label in [('Horizontal_RMSE_m','Horizontal RMSE'),('Position_3D_RMSE_m','3D RMSE'),('Horizontal_P95_m','Horizontal P95'),('Horizontal_Max_m','Horizontal max')]:
            ax.plot(SCALES,[r[key] for r in subset],'o-',label=label)
        scale_axis(ax); ax.set_ylabel('Error (m)'); ax.set_title(f'{group} sensitivity: position accuracy')
        save(fig, f'{prefix}_accuracy_comparison.png')
        # 同时展示相对参考解的误差与滤波器内部不确定性，两者不能混同。
        for i, title, label, suffix in [(0,'horizontal position error','Error (m)','horizontal_error'),(1,'horizontal uncertainty','Estimated STD (m)','horizontal_std')]:
            fig, ax = plt.subplots(figsize=(12,5))
            for n,s in zip(names,SCALES):
                ax.plot(elapsed[::step], curves[n][i], linewidth=.8, alpha=.8, label=f'{group} {s:g}x')
            ax.set_xlabel('Time (s)'); ax.set_ylabel(label); ax.set_title(f'{group} sensitivity: {title}'); ax.grid(True,alpha=.3); ax.legend()
            save(fig, f'{prefix}_{suffix}.png')
        fig, axes = plt.subplots(2,1,figsize=(9,8),sharex=True)
        for ax, keys, labels, unit in [(axes[0],['Velocity_N_RMSE_mps','Velocity_E_RMSE_mps','Velocity_D_RMSE_mps'],['North','East','Down'],'m/s'),(axes[1],['Roll_RMSE_deg','Pitch_RMSE_deg','Yaw_RMSE_deg'],['Roll','Pitch','Yaw'],'deg')]:
            for key,label in zip(keys,labels):
                ax.plot(SCALES,[r[key] for r in subset],'o-',label=label)
            scale_axis(ax); ax.set_ylabel(f'RMSE ({unit})')
        fig.suptitle(f'{group} sensitivity: velocity and attitude')
        save(fig, f'{prefix}_velocity_attitude.png')
        best = min(subset,key=lambda r:r['Horizontal_RMSE_m'])
        print(f'{group} 单因素扫描中水平 RMSE 最小组：{best["Case"]}，仅适用于本数据集与已测试倍率')
    print('Q 参数实验全部完成，结果目录：',run)


if __name__ == '__main__':
    main()
