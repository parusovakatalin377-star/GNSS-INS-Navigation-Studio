# -*- coding: utf-8 -*-
import numpy as np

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


