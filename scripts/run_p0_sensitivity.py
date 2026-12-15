# -*- coding: utf-8 -*-
"""KF-GINS 初始协方差单因素敏感性实验（13组）。
只修改初始标准差，不修改初始状态值、Q/R、原始数据或历史实验。
输出全程及启动阶段精度统计、独立配置、运行日志和图片。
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


FIELDS = {'POS': 'initposstd', 'VEL': 'initvelstd', 'ATT': 'initattstd'}
WINDOWS = (10, 30, 60, 120)
FILES = ('KF_GINS_Navresult.nav', 'KF_GINS_STD.txt', 'KF_GINS_IMU_ERR.txt')


def make_config(base, group=None, scale=1.0):
    """只修改一组初始标准差，初始位置、速度和姿态值完全不变。"""
    cfg = deepcopy(base)
    for name, key in FIELDS.items():
        values = np.asarray(base[key], dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f'初始标准差字段异常：{key}')
        if name == group:
            cfg[key] = (values * scale).tolist()
    return cfg


def save_csv(path, rows):
    """每完成一组即更新 CSV，保留中途已完成的结果。"""
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(ned, vel, att, sigma, mask):
    """统一使用参考解对齐后的有效样本；位置、速度与角度分别统计。"""
    p, v, a = ned[mask], vel[mask], att[mask]
    h = np.linalg.norm(p[:, :2], axis=1)
    d3 = np.linalg.norm(p, axis=1)
    pr, vr, ar = rmse(p, axis=0), rmse(v, axis=0), rmse(a, axis=0)
    return dict(Samples=len(h), Horizontal_RMSE_m=float(rmse(h)),
                Position_3D_RMSE_m=float(rmse(d3)), Horizontal_MAE_m=float(h.mean()),
                Horizontal_P95_m=float(np.percentile(h, 95)), Horizontal_Max_m=float(h.max()),
                North_RMSE_m=pr[0], East_RMSE_m=pr[1], Down_RMSE_m=pr[2],
                Velocity_N_RMSE_mps=vr[0], Velocity_E_RMSE_mps=vr[1],
                Velocity_D_RMSE_mps=vr[2], Velocity_3D_RMSE_mps=float(rmse(np.linalg.norm(v, axis=1))),
                Roll_RMSE_deg=ar[0], Pitch_RMSE_deg=ar[1], Yaw_RMSE_deg=ar[2],
                Mean_Horizontal_STD_m=float(sigma[mask].mean()))


def make_plots(run, full, windows, curves, elapsed, step):
    """每类参数输出三张图。统计用完整数据，曲线仅为展示降采样。"""
    by_name = {r['Case']: r for r in full}
    by_window = {(r['Case'], r['Window_s']): r for r in windows}
    early = elapsed < 120
    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(run/filename, dpi=180)
        plt.close(fig)
    def setup(ax, group, unit):
        ax.set_xscale('log')
        ax.set_xticks(SCALES, labels=[f'{s:g}' for s in SCALES])
        ax.set_xlabel(f'{group} initial STD multiplier')
        ax.set_ylabel(unit)
        ax.grid(True, alpha=.3)
        ax.legend(fontsize=8)
    for group in FIELDS:
        names = ['Baseline' if s == 1 else f'{group}_{s:g}' for s in SCALES]
        # 按参数类别选择最相关的启动阶段指标，同时保留其他状态指标。
        key, unit = {'POS': ('Position_3D_RMSE_m', 'Position RMSE (m)'),
                     'VEL': ('Velocity_3D_RMSE_mps', 'Velocity RMSE (m/s)'),
                     'ATT': ('Yaw_RMSE_deg', 'Yaw RMSE (deg)')}[group]
        fig, ax = plt.subplots(figsize=(9,5))
        for w in WINDOWS:
            ax.plot(SCALES, [by_window[n,w][key] for n in names], 'o-', label=f'First {w} s')
        ax.plot(SCALES, [by_name[n][key] for n in names], 's--', label='Full run')
        setup(ax, group, unit)
        ax.set_title(f'{group}: startup vs full-run accuracy')
        save(fig, f'{group.lower()}_startup_metrics.png')
        # 启动阶段误差曲线：位置、速度范数与航向角绝对误差。
        fig, axes = plt.subplots(3,1,figsize=(11,9),sharex=True)
        for n,s in zip(names,SCALES):
            for i, ax in enumerate(axes):
                ax.plot(elapsed[early], curves[n][0][i], lw=.8, label=f'{s:g}x')
        for ax, ylabel in zip(axes, ['Horizontal error (m)','3D velocity error (m/s)','Abs yaw error (deg)']):
            ax.set_ylabel(ylabel); ax.grid(True,alpha=.3); ax.legend(ncol=5,fontsize=8)
        axes[-1].set_xlabel('Time since navigation start (s)')
        fig.suptitle(f'{group}: first 120 s navigation errors')
        save(fig,f'{group.lower()}_startup_errors.png')
        # 估计水平不确定性与实际误差分开绘制，避免把 STD 当成真值误差。
        fig, axes = plt.subplots(2,1,figsize=(11,7))
        for n,s in zip(names,SCALES):
            axes[0].plot(elapsed[early],curves[n][0][3],lw=.8,label=f'{s:g}x')
            axes[1].plot(elapsed[::step],curves[n][1],lw=.8,label=f'{s:g}x')
        for ax,title in zip(axes,['First 120 s','Full run (display downsampled)']):
            ax.set_title(title); ax.set_xlabel('Time since navigation start (s)')
            ax.set_ylabel('Horizontal estimated STD (m)'); ax.grid(True,alpha=.3); ax.legend(ncol=5,fontsize=8)
        fig.suptitle(f'{group}: horizontal uncertainty')
        save(fig,f'{group.lower()}_uncertainty.png')


def main():
    root = Path(__file__).resolve().parents[1]
    project = root/'KF-GINS'
    dataset = project/'dataset'
    base = root/'results'/'baseline'
    exe = project/'bin'/'Release'/'KF-GINS.exe'
    for path in [exe, dataset/'GNSS-RTK.txt', dataset/'Leador-A15.txt', dataset/'truth.nav', base/'kf-gins.yaml', base/FILES[0]]:
        if not path.is_file():
            raise FileNotFoundError(path)
    # 根据已有结果估算13组实验的磁盘空间；不删除任何已有结果。
    size = sum((base/f).stat().st_size for f in FILES if (base/f).is_file())
    need = max(8*1024**3, int(size*13*1.25 + 512*1024**2))
    if shutil.disk_usage(root).free < need:
        raise RuntimeError(f'可用空间不足，建议保留 {need/1024**3:.1f} GiB')
    config = yaml.safe_load((base/'kf-gins.yaml').read_text(encoding='utf-8-sig'))
    make_config(config)
    for key in FIELDS.values():
        print(f'原始 {key}: {config[key]}')
    # 与 Q/R 实验沿用相同参考时刻与插值约束。
    truth = load_nav(dataset/'truth.nav', truth=True)
    baseline = load_nav(base/FILES[0])
    t = baseline[:,1].copy()
    target = truth[:,1]
    j = np.clip(np.searchsorted(t,target),1,len(t)-1)
    mask = (target>=t[0]) & (target<=t[-1]) & ((t[j]-t[j-1])<=MAX_GAP)
    ref = truth[mask]
    if len(ref)<2 or ref[-1,1]-t[0]<max(WINDOWS):
        raise ValueError('共同参考时间不足120秒')
    ref_xyz = blh_to_ecef(ref[:,2:5])
    # 时间零点为首条原始导航输出，不能把每个实验各自起点重新对齐。
    elapsed = ref[:,1]-t[0]
    old_ned, _, _ = evaluate(baseline,ref,ref_xyz)
    old_rmse = float(rmse(np.linalg.norm(old_ned[:,:2],axis=1)))
    del truth, baseline, old_ned
    run = root/'experiments'/'p0_sensitivity'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True,exist_ok=False)
    print(f'共同评价样本：{len(ref):,}；旧基准水平 RMSE：{old_rmse:.9f} m')
    print('实验目录：',run)
    cases = [('Baseline',None,1.)] + [(f'{g}_{s:g}',g,s) for g in FIELDS for s in SCALES if s!=1]
    full, windows, curves = [], [], {}
    step = max(1,len(ref)//30000)
    early = elapsed<120
    for idx,(name,group,scale) in enumerate(cases,1):
        out = run/name/'output'; out.mkdir(parents=True)
        cfg = make_config(config,group,scale)
        cfg.update(imupath=(dataset/'Leador-A15.txt').as_posix(),gnsspath=(dataset/'GNSS-RTK.txt').as_posix(),outputpath=out.as_posix())
        cfg_path=out.parent/'config.yaml'
        cfg_path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        print(f'\n[{idx}/{len(cases)}] {name}，初始标准差倍率 {scale:g}')
        start=time.perf_counter()
        with (out.parent/'run.log').open('w',encoding='utf-8') as log:
            subprocess.run([str(exe),str(cfg_path)],cwd=project,stdout=log,stderr=subprocess.STDOUT,check=True)
        runtime=time.perf_counter()-start
        for fn in FILES:
            if not (out/fn).is_file() or not (out/fn).stat().st_size:
                raise RuntimeError(f'输出缺失：{out/fn}，请查看 run.log')
        nav=load_nav(out/FILES[0])
        if len(nav)!=len(t) or not np.allclose(nav[:,1],t,rtol=0,atol=1e-6):
            raise ValueError(f'{name} 时间轴与基准不一致')
        ned,vel,att=evaluate(nav,ref,ref_xyz)
        std=np.loadtxt(out/FILES[1],ndmin=2)
        if std.shape!=(len(t),22) or not np.isfinite(std).all() or np.any(std[:,1:]<0) or not np.allclose(std[:,0],t,rtol=0,atol=1e-6):
            raise ValueError(f'{name} 标准差文件异常')
        sigma=np.linalg.norm(interp(t,std[:,1:3],ref[:,1]),axis=1)
        meta=dict(Case=name,Group=group or 'Baseline',STD_scale=scale,P0_block_scale=scale**2)
        row=dict(**meta,**metrics(ned,vel,att,sigma,np.ones(len(ref),dtype=bool)),Runtime_s=runtime)
        if name=='Baseline' and abs(row['Horizontal_RMSE_m']-old_rmse)>1e-5:
            raise RuntimeError('新旧基准水平 RMSE 不一致，请核对 EXE、原始数据及配置')
        full.append(row)
        for w in WINDOWS:
            m=(elapsed>=0)&(elapsed<w)
            if not m.any(): raise ValueError(f'启动窗口无有效样本：{w}s')
            windows.append(dict(**meta,Window_s=w,**metrics(ned,vel,att,sigma,m)))
        curves[name]=((np.linalg.norm(ned[early,:2],axis=1),np.linalg.norm(vel[early],axis=1),np.abs(att[early,2]),sigma[early].copy()),sigma[::step].copy())
        save_csv(run/'p0_sensitivity_metrics.csv',full)
        save_csv(run/'p0_startup_metrics.csv',windows)
        print(f'全程水平 RMSE={row["Horizontal_RMSE_m"]:.6f} m；前10秒水平 RMSE={windows[-4]["Horizontal_RMSE_m"]:.6f} m')
        del nav,ned,vel,att,std,sigma
    make_plots(run,full,windows,curves,elapsed,step)
    print('\nP0 实验完成：',run)


if __name__=='__main__':
    main()
