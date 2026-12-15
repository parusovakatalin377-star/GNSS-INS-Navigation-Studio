# -*- coding: utf-8 -*-
"""GNSS/INS 失锁性能评价 V2：修正恢复时刻插值边界；结果保存至 analysis_v2。
运行：python -u D:\\GNSS_INS\\scripts\\evaluate_outage_v2.py
可通过 --run 指定某次实验目录；通过 --no-show 只保存图片。
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# 1. 路径与实验评价参数（不会修改原始文件）
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / 'experiments' / 'gnss_outage' / '20261214_220252_660567'
BASE = ROOT / 'results' / 'baseline'
TRUTH = ROOT / 'KF-GINS' / 'dataset' / 'truth.nav'
MAX_GAP = 0.02       # 最大允许插值间隔：20 ms
THRESHOLD = 0.05     # 恢复误差阈值：5 cm
HOLD = 5.0           # 误差必须持续满足阈值至少5秒
RECOVERY_WINDOW = 120.0  # 恢复后最多观察120秒
PRE_WINDOW = 20.0    # 中断前展示20秒
DURATIONS = [10, 30, 60, 120]


def load_data(path, cols, time_col, allow_duplicates=False):
    """检查文件、列数、有限值及时间戳；仅参考真值允许去重。"""
    a = np.loadtxt(path, ndmin=2)
    if a.shape[1] != cols or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError(f'数据格式异常: {path}')
    dt = np.diff(a[:, time_col])
    if np.any(dt < 0):
        raise ValueError(f'存在倒序时间戳，不自动排序: {path}')
    duplicates = int(np.sum(dt == 0))
    if duplicates:
        if not allow_duplicates:
            raise ValueError(f'存在重复时间戳: {path}')
        # 与基准精度评价采用相同策略：保留相同时间戳的第一条记录
        a = a[np.r_[True, dt > 0]]
    if len(a) < 2:
        raise ValueError(f'有效数据不足: {path}')
    print(f'读取 {path.name}: {len(a):,} 行；去重 {duplicates:,} 行')
    return a


def blh_to_ecef(blh):
    """WGS84 纬度、经度、椭球高 -> 地心地固坐标，单位米。"""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2 - f)
    lat, lon = np.deg2rad(blh[:, :2]).T
    h = blh[:, 2]
    r = a / np.sqrt(1 - e2 * np.sin(lat)**2)
    return np.column_stack(((r+h)*np.cos(lat)*np.cos(lon),
                            (r+h)*np.cos(lat)*np.sin(lon),
                            (r*(1-e2)+h)*np.sin(lat)))


def ecef_delta_to_ned(delta, lat, lon):
    """将ECEF位置差投影到参考点的北、东、地坐标系。"""
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    x, y, z = delta.T
    n = -np.sin(lat)*np.cos(lon)*x - np.sin(lat)*np.sin(lon)*y + np.cos(lat)*z
    e = -np.sin(lon)*x + np.cos(lon)*y
    d = -np.cos(lat)*np.cos(lon)*x - np.cos(lat)*np.sin(lon)*y - np.sin(lat)*z
    return np.column_stack((n, e, d))


def valid_times(source, target):
    """只允许时间范围内的插值，且不跨越超过20ms的数据缺口。"""
    i = np.clip(np.searchsorted(source, target, side='left'), 1, len(source)-1)
    exact = (target == source[i]) | (target == source[i-1])
    return ((target >= source[0]) & (target <= source[-1]) &
            (exact | (source[i] - source[i-1] <= MAX_GAP)))


def interp(t, values, target):
    """对多列数据分别线性插值；调用前必须完成时间有效性检查。"""
    return np.column_stack([np.interp(target, t, values[:, j])
                            for j in range(values.shape[1])])


def outage_masks(source, target, last, first):
    """避免跨越恢复量测更新的插值点进入失锁/恢复指标。"""
    # searchsorted找到目标时刻的右端点；若精确匹配，左右端点相同
    right = np.clip(np.searchsorted(source, target, side='left'), 0, len(source)-1)
    exact = source[right] == target
    left = np.where(exact, right, np.maximum(right - 1, 0))
    valid = valid_times(source, target)
    # 恢复前评价：右端点必须也严格早于首次恢复观测
    before = valid & (target > last) & (target < first) & (source[right] < first)
    # 恢复后评价：左端点必须位于首次恢复观测时刻或之后
    after = valid & (target >= first) & (source[left] >= first)
    return before, after


def recovery_delay(t, error, restore):
    """返回连续5秒满足阈值的首个时刻距恢复观测的时间。
    如果120秒观察窗口内未确认恢复，则返回None；不能把未恢复写成0秒。
    """
    ids = np.flatnonzero((t >= restore) & (t <= restore + RECOVERY_WINDOW))
    start = None
    previous = None
    for i in ids:
        now = t[i]
        # 较大时间缺口或超阈值都会打断连续保持区间
        if previous is not None and now - previous > MAX_GAP:
            start = None
        if error[i] <= THRESHOLD:
            if start is None:
                start = now
            if now - start >= HOLD - 1e-9:
                return float(start - restore)
        else:
            start = None
        previous = now
    return None


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def save(fig, out, filename):
    fig.tight_layout()
    fig.savefig(out / filename, dpi=200, bbox_inches='tight')
    print(f'图片保存成功: {filename}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    # 2. 从上一次实验统计表读取实际观测缺口，而非猜测GNSS采样间隔
    with (run / 'experiment_summary.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = {int(float(r['Duration_s'])): r for r in csv.DictReader(f)}
    cases = []
    for duration in DURATIONS:
        r = rows[duration]
        case = dict(name=f'outage_{duration}s', duration=duration,
                    start=float(r['Outage_Start_s']), end=float(r['Outage_End_s']),
                    last=float(r['Last_GNSS_Before_s']), first=float(r['First_GNSS_After_s']),
                    removed=int(r['Removed_GNSS_Count']))
        if not case['last'] < case['start'] < case['end'] <= case['first']:
            raise ValueError(f'中断时间记录异常: {case}')
        cases.append(case)
    start = cases[0]['start']
    if any(c['start'] != start for c in cases):
        raise ValueError('四组实验的中断起点不同')
    lo = start - PRE_WINDOW
    hi = max(c['first'] for c in cases) + RECOVERY_WINDOW
    out = run / 'analysis_v2'
    out.mkdir(exist_ok=True)

    # 3. 读取真值和基准结果，统一使用同一批参考时间戳
    truth = load_data(TRUTH, 11, 1, allow_duplicates=True)
    truth = truth[(truth[:, 1] >= lo) & (truth[:, 1] <= hi)]
    nav0 = load_data(BASE / 'KF_GINS_Navresult.nav', 11, 1)
    full_t = nav0[:, 1].copy()
    # 仅保留评价区间附近的导航数据，减少后续计算量
    window = (full_t >= lo - 1) & (full_t <= hi + 1)
    nav0 = nav0[window]
    t_nav = nav0[:, 1]
    ref = truth[valid_times(t_nav, truth[:, 1])]
    if len(ref) < 2:
        raise ValueError('有效共同时间不足')
    t = ref[:, 1]
    if t[0] > lo + MAX_GAP or t[-1] < hi - MAX_GAP:
        print('注意：参考数据未完整覆盖预设分析窗口，恢复评价可能提前截止。')
    x = t - start
    ref_xyz = blh_to_ecef(ref[:, 2:5])
    origin = ref_xyz[0]
    ref_local = ecef_delta_to_ned(ref_xyz - origin, ref[0, 2], ref[0, 3])
    print(f'共同参考时刻: {len(t):,}；范围 {t[0]:.3f} ~ {t[-1]:.3f} s')

    def evaluate(nav, directory):
        """计算同一参考时刻的水平/三维误差、轨迹及滤波水平标准差。"""
        xyz = interp(nav[:, 1], blh_to_ecef(nav[:, 2:5]), t)
        ned = ecef_delta_to_ned(xyz - ref_xyz, ref[:, 2], ref[:, 3])
        local = ecef_delta_to_ned(xyz - origin, ref[0, 2], ref[0, 3])
        std = load_data(directory / 'KF_GINS_STD.txt', 22, 0)
        std_window = (std[:, 0] >= lo - 1) & (std[:, 0] <= hi + 1)
        std = std[std_window]
        if len(std) < 2 or np.any(std[:, 1:3] < 0):
            raise ValueError(f'标准差数据异常: {directory}')
        good = valid_times(std[:, 0], t)
        sigma = np.full(len(t), np.nan)
        # 对N、E方向估计方差求和后开根号，不能将其当作实际定位误差
        variances = interp(std[:, 0], std[:, 1:3]**2, t[good])
        sigma[good] = np.sqrt(np.sum(variances, axis=1))
        return dict(h=np.linalg.norm(ned[:, :2], axis=1),
                    p3=np.linalg.norm(ned, axis=1), local=local, sigma=sigma)

    results = {'Baseline': evaluate(nav0, BASE)}
    for c in cases:
        directory = run / c['name'] / 'output'
        nav = load_data(directory / 'KF_GINS_Navresult.nav', 11, 1)
        # 之前批量实验已检查各组时间一致；这里再检查一次以保证公平比较
        if len(nav) != len(full_t) or not np.allclose(nav[:, 1], full_t, atol=1e-6, rtol=0):
            raise ValueError(f'与基准时间序列不一致: {c["name"]}')
        nav = nav[window]
        if not valid_times(nav[:, 1], t).all():
            raise ValueError(f'存在不可插值的参考时刻: {c["name"]}')
        results[c['name']] = evaluate(nav, directory)

    # 4. 统计实际观测间隔内的误差，基准组使用完全相同的评价时刻
    stats = []
    for c in cases:
        v = results[c['name']]
        b = results['Baseline']
        # 不包含中断前最后一次观测和恢复后第一次观测的时刻
        mask, recovery_mask = outage_masks(t_nav, t, c['last'], c['first'])
        excluded = int(np.sum((t > c['last']) & (t < c['first']) & ~mask))
        idx = np.flatnonzero(mask)
        if len(idx) < 2:
            raise ValueError(f'失锁期间有效评价点不足: {c["name"]}')
        k = idx[-1]
        recovery = recovery_delay(t[recovery_mask], v['h'][recovery_mask], c['first'])
        observed = max(0., min(RECOVERY_WINDOW, float(t[-1] - c['first'])))
        r = dict(Duration_s=c['duration'], Removed_GNSS_Count=c['removed'],
                 Last_GNSS_Before_s=c['last'], First_GNSS_After_s=c['first'],
                 Actual_Gap_s=c['first']-c['last'], Eval_Samples=len(idx),
                 Excluded_Boundary_Samples=excluded,
                 Baseline_H_RMSE_m=rmse(b['h'][mask]),
                 Horizontal_RMSE_m=rmse(v['h'][mask]),
                 Position_3D_RMSE_m=rmse(v['p3'][mask]),
                 End_Eval_Time_s=float(t[k]), End_H_Error_m=float(v['h'][k]),
                 End_3D_Error_m=float(v['p3'][k]), Max_H_Error_m=float(np.max(v['h'][mask])),
                 Max_3D_Error_m=float(np.max(v['p3'][mask])),
                 Recovery_Time_s='' if recovery is None else recovery,
                 Recovery_Status='not_confirmed' if recovery is None else 'confirmed',
                 Recovery_Observation_s=observed, Recovery_Threshold_m=THRESHOLD,
                 Recovery_Hold_s=HOLD)
        stats.append(r)
        print(f"{c['name']}: 水平RMSE={r['Horizontal_RMSE_m']:.6f} m, "
              f"末端={r['End_H_Error_m']:.6f} m, "
              f"最大={r['Max_H_Error_m']:.6f} m, "
              f"恢复={'未确认' if recovery is None else f'{recovery:.3f} s'}")
    with (out / 'outage_metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)

    # 5. 绘图。降采样只用于显示，所有统计均使用完整有效参考时刻。
    step = max(1, len(t) // 25000)
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    styles = {'Baseline': 'black', **{c['name']: colors[i] for i,c in enumerate(cases)}}
    def draw_comparison(key, ylabel, title, filename):
        fig, ax = plt.subplots(figsize=(12, 6))
        for name, v in results.items():
            ax.plot(x[::step], v[key][::step], color=styles[name],
                    label=name, linewidth=1)
        ax.axvline(0, color='gray', linestyle='--', label='Nominal outage start')
        for c in cases:
            ax.axvline(c['first']-start, color=styles[c['name']], linestyle=':', alpha=.65)
        ax.set(xlabel='Time from nominal outage start (s)', ylabel=ylabel, title=title)
        ax.grid(alpha=.25)
        ax.legend()
        save(fig, out, filename)
    draw_comparison('h', 'Horizontal error (m)', 'GNSS outage: horizontal position error', 'outage_horizontal_error.png')
    draw_comparison('p3', '3D error (m)', 'GNSS outage: 3D position error', 'outage_3d_error.png')
    draw_comparison('sigma', 'sqrt(P_NN + P_EE) (m)', 'GNSS outage: estimated horizontal uncertainty', 'outage_position_std.png')

    # 每组只绘制实际观测缺口内的局部轨迹，使用共同原点、不分别归零
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, c in zip(axes.flat, cases):
        mask, _ = outage_masks(t_nav, t, c['last'], c['first'])
        idx = np.flatnonzero(mask)
        for name, loc, style in [('Reference', ref_local, 'black'),
                                  ('Baseline', results['Baseline']['local'], 'gray'),
                                  (c['name'], results[c['name']]['local'], styles[c['name']])]:
            j = idx[::step]
            ax.plot(loc[j,1], loc[j,0], label=name, color=style,
                    linestyle='--' if name == c['name'] else '-')
        ax.set(title=c['name'], xlabel='East (m)', ylabel='North (m)')
        ax.set_aspect('equal', adjustable='box')
        ax.legend(fontsize=8)
        ax.grid(alpha=.25)
    save(fig, out, 'outage_trajectory_comparison.png')

    # 以实际恢复后首次GNSS观测时刻为零点比较恢复过程
    fig, ax = plt.subplots(figsize=(12,6))
    for c in cases:
        _, recovery_mask = outage_masks(t_nav, t, c['last'], c['first'])
        ids = np.flatnonzero(recovery_mask & (t <= c['first']+RECOVERY_WINDOW))
        j = ids[::step]
        ax.plot(t[j]-c['first'], results[c['name']]['h'][j],
                color=styles[c['name']], label=c['name'])
    ax.axhline(THRESHOLD, linestyle='--', color='gray', label='0.05 m threshold')
    ax.set(xlabel='Time after first available GNSS observation (s)', ylabel='Horizontal error (m)', title='GNSS recovery comparison')
    ax.grid(alpha=.25)
    ax.legend()
    save(fig, out, 'outage_recovery.png')

    fig, ax = plt.subplots(figsize=(10,6))
    k = np.arange(len(cases))
    for offset, key, label in [(-.25,'Horizontal_RMSE_m','RMSE'),(0,'End_H_Error_m','End error'),(.25,'Max_H_Error_m','Max error')]:
        ax.bar(k+offset, [r[key] for r in stats], width=.24, label=label)
    ax.set_xticks(k, [f'{d} s' for d in DURATIONS])
    ax.set(xlabel='Nominal outage duration', ylabel='Horizontal error (m)', title='Outage performance metrics')
    ax.legend()
    ax.grid(axis='y', alpha=.25)
    save(fig, out, 'outage_metrics_comparison.png')
    print(f'\nGNSS失锁性能评价完成。结果目录：{out}')
    if args.no_show:
        plt.close('all')
    else:
        plt.show()


if __name__ == '__main__':
    main()
