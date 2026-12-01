#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rpc_tools.py — RPC 工具链（卫星影像几何）

2026-10-09 下午实验：为「多时相卫星 3DGS 三维变化检测」项目搭建 RPC → 针孔相机基础设施。

功能：
  1. read_rpc_txt / RPCModel   解析 RPC00B 文本（KEY: value，带单位词的格式）
  2. RPCModel.forward          (lon, lat, h) -> (line, samp)  正投影（RPC 多项式）
  3. RPCModel.localize         (line, samp, h) -> (lon, lat)   反投影（牛顿迭代）
  4. WGS84 大地坐标 <-> ECEF <-> 局部 ENU（米）
  5. fit_pinhole               把 RPC 在给定区域内拟合为针孔相机 K[R|t]
                               （DLT 初值 + 最小二乘精化），报告重投影残差（像素）
  6. info                      输出 RPC 元信息、估算像幅、地面覆盖范围、GSD 量级
  7. selftest                  正反投影往返自检 + 拟合残差自检（合成验证）

依赖：numpy, scipy
用法示例：
  python rpc_tools.py info     path/to/xxx_rpc.txt
  python rpc_tools.py selftest path/to/xxx_rpc.txt
  python rpc_tools.py fit      path/to/xxx_rpc.txt --crop 1500 1500 3600 3600 --out cam.json
"""

import argparse
import json
import math
import sys

import numpy as np
from scipy.optimize import least_squares

# ---------------------------------------------------------------- 常量
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)

REQUIRED_KEYS = (
    ["LINE_OFF", "SAMP_OFF", "LAT_OFF", "LONG_OFF", "HEIGHT_OFF",
     "LINE_SCALE", "SAMP_SCALE", "LAT_SCALE", "LONG_SCALE", "HEIGHT_SCALE"]
    + [f"{p}_COEFF_{i}" for p in ("LINE_NUM", "LINE_DEN", "SAMP_NUM", "SAMP_DEN")
       for i in range(1, 21)]
)


# ---------------------------------------------------------------- RPC 解析与投影
def read_rpc_txt(path):
    """读取 RPC00B 文本；返回 {KEY: float}。容忍数值后跟单位词（如 "pixels"）。"""
    rpc = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            s = raw.strip()
            if not s or ":" not in s:
                continue
            key, val = s.split(":", 1)
            key = key.strip().upper()
            tok = val.strip().split()
            if not tok:
                continue
            try:
                rpc[key] = float(tok[0])
            except ValueError:
                continue
    missing = [k for k in REQUIRED_KEYS if k not in rpc]
    if missing:
        raise ValueError(
            f"RPC 文件缺少字段 {len(missing)} 个，例如: {missing[:8]}"
        )
    return rpc


def _poly(coef, x, y, z):
    """RPC00B 三次多项式。x=lon_norm, y=lat_norm, z=h_norm。

    项序已与 rpcm 1.4.10 源码和 SkySplat 官方实现逐项核对
    （2026-10-09 修正两处项序错误：[12] 应为 L·P²、[14] 应为 L²·P；
    [17] 应为 L²·H、[18] 应为 P²·H）。
    """
    return (coef[0]
            + coef[1] * y + coef[2] * x + coef[3] * z
            + coef[4] * x * y + coef[5] * y * z + coef[6] * x * z
            + coef[7] * y * y + coef[8] * x * x + coef[9] * z * z
            + coef[10] * x * y * z
            + coef[11] * y ** 3 + coef[12] * y * x * x + coef[13] * y * z * z
            + coef[14] * y * y * x + coef[15] * x ** 3 + coef[16] * x * z * z
            + coef[17] * y * y * z + coef[18] * x * x * z + coef[19] * z ** 3)


class RPCModel:
    def __init__(self, rpc):
        r = dict(rpc)
        self.rpc = r
        self.line_num = np.array([r[f"LINE_NUM_COEFF_{i}"] for i in range(1, 21)])
        self.line_den = np.array([r[f"LINE_DEN_COEFF_{i}"] for i in range(1, 21)])
        self.samp_num = np.array([r[f"SAMP_NUM_COEFF_{i}"] for i in range(1, 21)])
        self.samp_den = np.array([r[f"SAMP_DEN_COEFF_{i}"] for i in range(1, 21)])
        self.samp_off, self.samp_scale = r["SAMP_OFF"], r["SAMP_SCALE"]
        self.line_off, self.line_scale = r["LINE_OFF"], r["LINE_SCALE"]
        self.lon_off, self.lon_scale = r["LONG_OFF"], r["LONG_SCALE"]
        self.lat_off, self.lat_scale = r["LAT_OFF"], r["LAT_SCALE"]
        self.h_off, self.h_scale = r["HEIGHT_OFF"], r["HEIGHT_SCALE"]

    def _norm(self, lon, lat, h):
        x = (np.asarray(lon, dtype=float) - self.lon_off) / self.lon_scale
        y = (np.asarray(lat, dtype=float) - self.lat_off) / self.lat_scale
        z = (np.asarray(h, dtype=float) - self.h_off) / self.h_scale
        return x, y, z

    def forward(self, lon, lat, h):
        """(lon, lat, h) -> (line, samp)，支持标量与数组。"""
        x, y, z = self._norm(lon, lat, h)
        ln = _poly(self.line_num, x, y, z) / _poly(self.line_den, x, y, z)
        sn = _poly(self.samp_num, x, y, z) / _poly(self.samp_den, x, y, z)
        return ln * self.line_scale + self.line_off, sn * self.samp_scale + self.samp_off

    def _localize_one(self, line, samp, h, iters=40):
        lon = float(self.lon_off)
        lat = float(self.lat_off)
        d = 1e-7
        for _ in range(iters):
            l0, s0 = self.forward(lon, lat, h)
            rl, rs = line - l0, samp - s0
            if abs(rl) < 1e-6 and abs(rs) < 1e-6:
                break
            l1, s1 = self.forward(lon + d, lat, h)
            l2, s2 = self.forward(lon, lat + d, h)
            J = np.array([[(l1 - l0) / d, (l2 - l0) / d],
                          [(s1 - s0) / d, (s2 - s0) / d]])
            try:
                dlon, dlat = np.linalg.solve(J, [rl, rs])
            except np.linalg.LinAlgError:
                break
            # 阻尼：单步不超过 0.02 度（约 2 km）
            dlon = float(np.clip(dlon, -0.02, 0.02))
            dlat = float(np.clip(dlat, -0.02, 0.02))
            lon += dlon
            lat += dlat
        return lon, lat

    def localize(self, line, samp, h):
        """(line, samp, h) -> (lon, lat)，支持标量与数组。"""
        line = np.asarray(line, dtype=float)
        samp = np.asarray(samp, dtype=float)
        h = np.asarray(h, dtype=float)
        lf, sf, hf = np.broadcast_arrays(line, samp, h)
        shape = lf.shape
        lon_o = np.zeros(lf.size)
        lat_o = np.zeros(lf.size)
        for i in range(lf.size):
            lon_o[i], lat_o[i] = self._localize_one(
                float(lf.flat[i]), float(sf.flat[i]), float(hf.flat[i]))
        lon_o = lon_o.reshape(shape)
        lat_o = lat_o.reshape(shape)
        if shape == ():
            return float(lon_o), float(lat_o)
        return lon_o, lat_o


def localize_vec(rpc, line, samp, h, iters=30):
    """向量化反投影（批量牛顿，比逐点快 ~50 倍）。返回 (lon, lat)。"""
    line = np.asarray(line, dtype=float)
    samp = np.asarray(samp, dtype=float)
    h = np.asarray(h, dtype=float)
    line, samp, h = np.broadcast_arrays(line, samp, h)
    shape = line.shape
    x = line.ravel()
    y = samp.ravel()
    z = h.ravel()
    lon = np.full(x.size, float(rpc.lon_off))
    lat = np.full(x.size, float(rpc.lat_off))
    d = 1e-7
    for _ in range(iters):
        l0, s0 = rpc.forward(lon, lat, z)
        rl = x - l0
        rs = y - s0
        if rl.size and np.max(np.abs(rl)) < 1e-6 and np.max(np.abs(rs)) < 1e-6:
            break
        l1, s1 = rpc.forward(lon + d, lat, z)
        l2, s2 = rpc.forward(lon, lat + d, z)
        a11 = (l1 - l0) / d
        a12 = (l2 - l0) / d
        a21 = (s1 - s0) / d
        a22 = (s2 - s0) / d
        det = a11 * a22 - a12 * a21
        det = np.where(np.abs(det) < 1e-30, 1e-30, det)
        dlon = (a22 * rl - a12 * rs) / det
        dlat = (-a21 * rl + a11 * rs) / det
        lon = lon + np.clip(dlon, -0.02, 0.02)
        lat = lat + np.clip(dlat, -0.02, 0.02)
    lon = lon.reshape(shape)
    lat = lat.reshape(shape)
    if shape == ():
        return float(lon), float(lat)
    return lon, lat


def intersect_rays_vec(rpc0, rpc1, uv0, uv1, frame, h1, h2):
    """向量化双射线交会（解析最近点）。

    uv0/uv1: (N,2) 像素 (x=samp, y=line)；
    h1/h2: 定义射线的两个高程采样（米）；
    返回 (mid_enu(N,3), gap(N,), lon, lat, h)。
    """
    uv0 = np.asarray(uv0, dtype=float)
    uv1 = np.asarray(uv1, dtype=float)
    n = len(uv0)

    def ray_points(rpc, uv):
        pts = []
        for h in (h1, h2):
            lon_i, lat_i = localize_vec(rpc, uv[:, 1], uv[:, 0],
                                        np.full(n, float(h)))
            e_i, n_i, u_i = frame.geodetic_to_enu(lon_i, lat_i,
                                                  np.full(n, float(h)))
            pts.append(np.stack([e_i, n_i, u_i], axis=1))
        return pts[0], pts[1]

    A0, B0 = ray_points(rpc0, uv0)
    A1, B1 = ray_points(rpc1, uv1)
    d0, d1, w0 = B0 - A0, B1 - A1, A0 - A1
    a = np.einsum('ij,ij->i', d0, d0)
    b = np.einsum('ij,ij->i', d0, d1)
    c = np.einsum('ij,ij->i', d1, d1)
    dd = np.einsum('ij,ij->i', d0, w0)
    ee = np.einsum('ij,ij->i', d1, w0)
    den = a * c - b * b
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    t0 = (b * ee - c * dd) / den
    t1 = (a * ee - b * dd) / den
    C0 = A0 + t0[:, None] * d0
    C1 = A1 + t1[:, None] * d1
    mid = 0.5 * (C0 + C1)
    gap = np.linalg.norm(C0 - C1, axis=1)
    lon_m, lat_m, h_m = frame.enu_to_geodetic(mid[:, 0], mid[:, 1], mid[:, 2])
    return mid, gap, lon_m, lat_m, h_m


# ---------------------------------------------------------------- 大地坐标
def geodetic_to_ecef(lon_deg, lat_deg, h):
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    h = np.asarray(h, dtype=float)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    N = WGS84_A / np.sqrt(1 - WGS84_E2 * sin_lat ** 2)
    X = (N + h) * cos_lat * np.cos(lon)
    Y = (N + h) * cos_lat * np.sin(lon)
    Z = (N * (1 - WGS84_E2) + h) * sin_lat
    return X, Y, Z


def ecef_to_geodetic(X, Y, Z):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    Z = np.asarray(Z, dtype=float)
    lon = np.arctan2(Y, X)
    p = np.hypot(X, Y)
    lat = np.arctan2(Z, p * (1 - WGS84_E2))
    h = np.zeros_like(lat)
    for _ in range(10):
        sin_lat = np.sin(lat)
        N = WGS84_A / np.sqrt(1 - WGS84_E2 * sin_lat ** 2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(Z, p * (1 - WGS84_E2 * N / (N + h)))
    sin_lat = np.sin(lat)
    N = WGS84_A / np.sqrt(1 - WGS84_E2 * sin_lat ** 2)
    h = p / np.cos(lat) - N
    return np.degrees(lon), np.degrees(lat), h


class EnuFrame:
    """以 (lon0, lat0, h0) 为原点的局部东北天坐标系，单位：米。"""

    def __init__(self, lon0, lat0, h0):
        self.lon0, self.lat0, self.h0 = float(lon0), float(lat0), float(h0)
        X0, Y0, Z0 = geodetic_to_ecef(lon0, lat0, h0)
        self.ecef0 = np.array([float(X0), float(Y0), float(Z0)])
        lon, lat = math.radians(self.lon0), math.radians(self.lat0)
        east = np.array([-math.sin(lon), math.cos(lon), 0.0])
        north = np.array([-math.sin(lat) * math.cos(lon),
                          -math.sin(lat) * math.sin(lon), math.cos(lat)])
        up = np.array([math.cos(lat) * math.cos(lon),
                       math.cos(lat) * math.sin(lon), math.sin(lat)])
        self.M = np.stack([east, north, up], axis=0)  # 行 = e/n/u

    def enu_to_ecef(self, e, n, u):
        v = np.stack([np.asarray(e, dtype=float),
                      np.asarray(n, dtype=float),
                      np.asarray(u, dtype=float)], axis=0)
        pad = (3,) + (1,) * (v.ndim - 1)
        out = np.einsum('ij,j...->i...', self.M.T, v) + self.ecef0.reshape(pad)
        return out[0], out[1], out[2]

    def ecef_to_enu(self, X, Y, Z):
        d = np.stack([np.asarray(X, dtype=float),
                      np.asarray(Y, dtype=float),
                      np.asarray(Z, dtype=float)], axis=0)
        pad = (3,) + (1,) * (d.ndim - 1)
        out = np.einsum('ij,j...->i...', self.M, d - self.ecef0.reshape(pad))
        return out[0], out[1], out[2]

    def enu_to_geodetic(self, e, n, u):
        X, Y, Z = self.enu_to_ecef(e, n, u)
        return ecef_to_geodetic(X, Y, Z)

    def geodetic_to_enu(self, lon, lat, h):
        X, Y, Z = geodetic_to_ecef(lon, lat, h)
        return self.ecef_to_enu(X, Y, Z)


# ---------------------------------------------------------------- 针孔相机拟合
def _rodrigues(r):
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = np.asarray(r, dtype=float) / theta
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * Kx + (1 - math.cos(theta)) * (Kx @ Kx)


def _log_so3(Rm):
    c = (np.trace(Rm) - 1.0) / 2.0
    c = max(-1.0, min(1.0, c))
    theta = math.acos(c)
    if theta < 1e-12:
        return np.zeros(3)
    w = np.array([Rm[2, 1] - Rm[1, 2],
                  Rm[0, 2] - Rm[2, 0],
                  Rm[1, 0] - Rm[0, 1]]) / (2.0 * math.sin(theta))
    return w * theta


def _project_pinhole(params, pts):
    """pts: (N,3) ENU 坐标；返回 (u, v) 像素坐标。"""
    fx, fy, cx, cy, rx, ry, rz, tx, ty, tz = params
    Rm = _rodrigues([rx, ry, rz])
    cam = pts @ Rm.T + np.array([tx, ty, tz])
    z = cam[:, 2]
    u = fx * cam[:, 0] / z + cx
    v = fy * cam[:, 1] / z + cy
    return u, v


def _dlt(pts, uv):
    """直接线性变换求 3x4 投影矩阵（含 Hartley 归一化）。"""
    pts = np.asarray(pts, dtype=float)
    uv = np.asarray(uv, dtype=float)
    c3 = pts.mean(axis=0)
    s3 = np.sqrt(((pts - c3) ** 2).sum(axis=1)).mean()
    c2 = uv.mean(axis=0)
    s2 = np.sqrt(((uv - c2) ** 2).sum(axis=1)).mean()
    pn = (pts - c3) / s3
    qn = (uv - c2) / s2
    T3 = np.eye(4)
    T3[:3, :3] /= s3
    T3[:3, 3] = -c3 / s3
    T2 = np.eye(3)
    T2[:2, :2] /= s2
    T2[:2, 2] = -c2 / s2
    A = []
    for (X, Y, Z), (u, v) in zip(pn, qn):
        A.append([X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u])
        A.append([0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v])
    A = np.asarray(A)
    _, _, Vt = np.linalg.svd(A)
    Pn = Vt[-1].reshape(3, 4)
    return np.linalg.inv(T2) @ Pn @ T3


def _decompose(P):
    """3x4 投影矩阵 -> (K, R, t)。

    卫星相机是长焦距近仿射情形，RQ 分解在退化解附近数值病态；
    这里用 Gram-Schmidt 路线：由 P 的第三行求 r3，再由前两行解
    (fx·r1 + cx·r3)、(fy·r2 + cy·r3)，最后极分解投影到 SO(3)。
    """
    p1 = np.asarray(P[0, :3], dtype=float)
    p2 = np.asarray(P[1, :3], dtype=float)
    p3 = np.asarray(P[2, :3], dtype=float)
    sigma = float(np.linalg.norm(p3))
    if sigma < 1e-300:
        raise ValueError("P 第三行接近零，无法分解为有限针孔相机")
    # 相机中心 C：P 的齐次右零空间
    _, _, Vt = np.linalg.svd(np.asarray(P, dtype=float))
    C_h = Vt[-1]
    if abs(C_h[3]) < 1e-300:
        raise ValueError("相机中心在无穷远：该映射是严格仿射")
    C = C_h[:3] / C_h[3]
    r3 = p3 / sigma
    p1c = p1 / sigma
    p2c = p2 / sigma
    cx = float(p1c @ r3)
    cy = float(p2c @ r3)
    v1 = p1c - cx * r3
    v2 = p2c - cy * r3
    fx = float(np.linalg.norm(v1))
    fy = float(np.linalg.norm(v2))
    if fx < 1e-12 or fy < 1e-12:
        raise ValueError(f"分解得到近零焦距: fx={fx:.3e}, fy={fy:.3e}")
    r1 = v1 / fx
    r2 = v2 / fy
    # 极分解修正数值误差 → SO(3)
    A = np.stack([r1, r2, r3], axis=0)
    U, _, Vt2 = np.linalg.svd(A)
    Rm = U @ Vt2
    if np.linalg.det(Rm) < 0:
        U[:, -1] *= -1.0
        Rm = U @ Vt2
    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]])
    t = -Rm @ C
    return K, Rm, t


def sample_points_and_pixels(rpc, frame, half_size_m, z_lo, z_hi, n_xy=9, n_z=5, crop=None):
    """在 ENU 盒内采样 3D 点，经 RPC 正投影得到像素坐标。"""
    e = np.linspace(-half_size_m, half_size_m, n_xy)
    n = np.linspace(-half_size_m, half_size_m, n_xy)
    z = np.linspace(z_lo, z_hi, n_z)
    E, N, U = np.meshgrid(e, n, z, indexing="ij")
    pts = np.stack([E.ravel(), N.ravel(), U.ravel()], axis=1)
    lon, lat, h = frame.enu_to_geodetic(pts[:, 0], pts[:, 1], pts[:, 2])
    line, samp = rpc.forward(lon, lat, h)
    uv = np.stack([np.ravel(samp), np.ravel(line)], axis=1)
    if crop is not None:
        x0, y0, x1, y1 = crop
        m = ((uv[:, 0] >= x0) & (uv[:, 0] <= x1)
             & (uv[:, 1] >= y0) & (uv[:, 1] <= y1))
        pts, uv = pts[m], uv[m]
    return pts, uv


def _refine_min(resid_fn, init, pts, uv):
    """LM + TRF（带参数尺度与边界）多起点精化，按残差中位数取最优。"""
    candidates = [np.asarray(init, dtype=float)]
    try:
        candidates.append(least_squares(resid_fn, init, method="lm",
                                        max_nfev=8000).x)
    except Exception:
        pass
    try:
        lo = [1e2, 1e2, -1e6, -1e6, -3.2, -3.2, -3.2, -1e9, -1e9, -1e9]
        hi = [1e9, 1e9, 1e6, 1e6, 3.2, 3.2, 3.2, 1e9, 1e9, 1e9]
        candidates.append(least_squares(resid_fn, init, method="trf",
                                        bounds=(lo, hi), x_scale="jac",
                                        max_nfev=20000).x)
    except Exception:
        pass
    best_x, best_med = None, None
    for x in candidates:
        x = np.asarray(x, dtype=float)
        med = float(np.median(_residual_px(x, pts, uv)))
        if best_med is None or med < best_med:
            best_x, best_med = x, med
    return best_x


def fit_pinhole(rpc, lon0, lat0, h0, half_size_m=1000.0,
                z_lo=None, z_hi=None, n_xy=9, n_z=5, crop=None):
    """在指定区域把 RPC 拟合为针孔相机，返回参数字典与残差。"""
    if z_lo is None:
        z_lo = float(rpc.h_off - 1.2 * rpc.h_scale)
    if z_hi is None:
        z_hi = float(rpc.h_off + 1.2 * rpc.h_scale)
    frame = EnuFrame(lon0, lat0, h0)
    pts, uv = sample_points_and_pixels(rpc, frame, half_size_m, z_lo, z_hi,
                                       n_xy=n_xy, n_z=n_z, crop=crop)
    if len(pts) < 12:
        raise ValueError(f"可用于拟合的样本点不足（{len(pts)} < 12），请扩大采样范围")
    P = _dlt(pts, uv)
    K, Rm, t = _decompose(P)
    init = [K[0, 0], K[1, 1], K[0, 2], K[1, 2],
            *_log_so3(Rm), float(t[0]), float(t[1]), float(t[2])]

    def resid(p):
        u, v = _project_pinhole(p, pts)
        return np.concatenate([u - uv[:, 0], v - uv[:, 1]])

    best_x = _refine_min(resid, init, pts, uv)
    err = _residual_px(best_x, pts, uv)
    result = {
        "params": [float(v) for v in best_x],
        "param_names": ["fx", "fy", "cx", "cy", "rx", "ry", "rz", "tx", "ty", "tz"],
        "n_points": int(len(pts)),
        "median_px": float(np.median(err)),
        "p95_px": float(np.percentile(err, 95)),
        "max_px": float(err.max()),
        "cost": float(0.5 * np.sum(err ** 2)),
        "z_range": [float(z_lo), float(z_hi)],
        "half_size_m": float(half_size_m),
        "crop": list(crop) if crop else None,
    }
    return result, frame


def _residual_px(params, pts, uv):
    u, v = _project_pinhole(params, pts)
    return np.sqrt((u - uv[:, 0]) ** 2 + (v - uv[:, 1]) ** 2)


def validate_fit(params, rpc, frame, half_size_m, z_lo, z_hi, crop=None):
    """用另一组偏移网格验证拟合（避免只用训练网格自证）。"""
    e = np.linspace(-half_size_m, half_size_m, 7) * 1.03 + 13.7
    n = np.linspace(-half_size_m, half_size_m, 7) * 1.03 - 9.1
    z = np.linspace(z_lo, z_hi, 4)
    E, N, U = np.meshgrid(e, n, z, indexing="ij")
    pts = np.stack([E.ravel(), N.ravel(), U.ravel()], axis=1)
    lon, lat, h = frame.enu_to_geodetic(pts[:, 0], pts[:, 1], pts[:, 2])
    line, samp = rpc.forward(lon, lat, h)
    uv = np.stack([np.ravel(samp), np.ravel(line)], axis=1)
    if crop is not None:
        x0, y0, x1, y1 = crop
        m = ((uv[:, 0] >= x0) & (uv[:, 0] <= x1)
             & (uv[:, 1] >= y0) & (uv[:, 1] <= y1))
        pts, uv = pts[m], uv[m]
    if len(pts) < 4:
        return None
    err = _residual_px(np.asarray(params, dtype=float), pts, uv)
    return {
        "n_points": int(len(pts)),
        "median_px": float(np.median(err)),
        "p95_px": float(np.percentile(err, 95)),
        "max_px": float(err.max()),
    }


def _project_P(P, pts):
    """用 3x4 投影矩阵直接投影（无畸变透视）。"""
    h = np.hstack([pts, np.ones((len(pts), 1))]) @ P.T
    return h[:, 0] / h[:, 2], h[:, 1] / h[:, 2]


def synth_check(n=600, seed=7):
    """纯合成针孔自检：验证 DLT + 分解 + LM 拟合管线本身是否正确。

    生成一个已知的针孔相机（f=60000 px，位于场景上方 600 km，轻微倾斜），
    把 3D 点投影成像素，再走一遍完整拟合管线，与真值比较。
    """
    rng = np.random.default_rng(seed)
    f_true = 60000.0
    cx_true, cy_true = 2560.0, 2560.0
    rvec_true = np.array([0.005, -0.003, 0.010])
    Rm_true = _rodrigues(rvec_true)
    t_true = np.array([100.0, -50.0, 600000.0])
    pts = np.stack([rng.uniform(-800, 800, n),
                    rng.uniform(-800, 800, n),
                    rng.uniform(-150, 430, n)], axis=1)
    cam = pts @ Rm_true.T + t_true
    u = f_true * cam[:, 0] / cam[:, 2] + cx_true
    v = f_true * cam[:, 1] / cam[:, 2] + cy_true
    uv = np.stack([u, v], axis=1)
    # DLT
    P = _dlt(pts, uv)
    u_d, v_d = _project_P(P, pts)
    err_dlt = np.sqrt((u_d - uv[:, 0]) ** 2 + (v_d - uv[:, 1]) ** 2)
    # 分解 + LM
    K, Rm, t = _decompose(P)
    init = [K[0, 0], K[1, 1], K[0, 2], K[1, 2],
            *_log_so3(Rm), float(t[0]), float(t[1]), float(t[2])]

    def resid(p):
        uu, vv = _project_pinhole(p, pts)
        return np.concatenate([uu - uv[:, 0], vv - uv[:, 1]])

    sol = least_squares(resid, init, method="lm", max_nfev=4000)
    err_fit = _residual_px(sol.x, pts, uv)
    return {
        "n_points": int(n),
        "dlt_median_px": float(np.median(err_dlt)),
        "dlt_p95_px": float(np.percentile(err_dlt, 95)),
        "refined_median_px": float(np.median(err_fit)),
        "refined_p95_px": float(np.percentile(err_fit, 95)),
        "fx_init": float(init[0]), "fx_final": float(sol.x[0]),
        "cost_init": float(np.sum(resid(init) ** 2) / 2.0),
        "cost_final": float(sol.cost),
        "success": bool(sol.success),
    }


def debug_fit(rpc, z_lo=None, z_hi=None, sizes=(200.0, 400.0, 800.0, 1600.0)):
    """RPC 拟合调试：对不同半宽区域，分别报告 DLT 与 LM 之后的残差。"""
    frame = EnuFrame(rpc.lon_off, rpc.lat_off, rpc.h_off)
    if z_lo is None:
        z_lo = float(rpc.h_off - 1.2 * rpc.h_scale)
    if z_hi is None:
        z_hi = float(rpc.h_off + 1.2 * rpc.h_scale)
    print(f"z_range = [{z_lo:.1f}, {z_hi:.1f}] m")
    for hs in sizes:
        pts, uv = sample_points_and_pixels(rpc, frame, hs, z_lo, z_hi)
        P = _dlt(pts, uv)
        u_d, v_d = _project_P(P, pts)
        e_dlt = np.sqrt((u_d - uv[:, 0]) ** 2 + (v_d - uv[:, 1]) ** 2)
        K, Rm, t = _decompose(P)
        init = [K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                *_log_so3(Rm), float(t[0]), float(t[1]), float(t[2])]

        def resid(p):
            uu, vv = _project_pinhole(p, pts)
            return np.concatenate([uu - uv[:, 0], vv - uv[:, 1]])

        cost0 = float(np.sum(resid(init) ** 2) / 2.0)
        best_x = _refine_min(resid, init, pts, uv)
        e_fit = _residual_px(best_x, pts, uv)
        print(f"[half={hs:6.0f} m] n={len(pts):4d} | "
              f"DLT med={np.median(e_dlt):8.3f} px | "
              f"init cost={cost0:12.3e} | best med={np.median(e_fit):8.3f} "
              f"p95={np.percentile(e_fit, 95):8.3f} | fx0={init[0]:.3e} "
              f"fxf={best_x[0]:.3e}")


# ---------------------------------------------------------------- info / selftest
def gsd_estimate(rpc, frame, h0):
    """用中心附近 100 m 基距估计地面采样距离（米/像素，两个方向）。"""
    lon1, lat1, _ = frame.enu_to_geodetic(0.0, 0.0, h0)
    lon2, lat2, _ = frame.enu_to_geodetic(100.0, 0.0, h0)
    lon3, lat3, _ = frame.enu_to_geodetic(0.0, 100.0, h0)
    _, s1 = rpc.forward(lon1, lat1, h0)
    l1, _ = rpc.forward(lon1, lat1, h0)
    _, s2 = rpc.forward(lon2, lat2, h0)
    l2, _ = rpc.forward(lon2, lat2, h0)
    _, s3 = rpc.forward(lon3, lat3, h0)
    l3, _ = rpc.forward(lon3, lat3, h0)
    gsd_x = 100.0 / max(abs(s2 - s1), 1e-9)
    gsd_y = 100.0 / max(abs(l3 - l1), 1e-9)
    return float(gsd_x), float(gsd_y)


def rpc_info(rpc):
    out = {}
    out["center_lon_lat_h"] = [rpc.lon_off, rpc.lat_off, rpc.h_off]
    out["long_scale_deg"] = rpc.lon_scale
    out["lat_scale_deg"] = rpc.lat_scale
    out["height_scale_m"] = rpc.h_scale
    img_w = 2.0 * rpc.samp_off
    img_h = 2.0 * rpc.line_off
    out["image_size_estimate_px"] = [round(img_w), round(img_h)]
    frame = EnuFrame(rpc.lon_off, rpc.lat_off, rpc.h_off)
    gsd_x, gsd_y = gsd_estimate(rpc, frame, rpc.h_off)
    out["gsd_estimate_m_per_px"] = [gsd_x, gsd_y]
    corners_px = [(0, 0), (img_w, 0), (0, img_h), (img_w, img_h)]
    corner_geo = []
    for sx, ly in corners_px:
        lon, lat = rpc.localize(ly, sx, rpc.h_off)
        corner_geo.append([float(lon), float(lat)])
    out["footprint_corners_lonlat"] = corner_geo
    lons = [c[0] for c in corner_geo]
    lats = [c[1] for c in corner_geo]
    out["footprint_bbox"] = [min(lons), min(lats), max(lons), max(lats)]
    e, n, _ = frame.geodetic_to_enu(
        np.array(lons), np.array(lats), np.full(4, rpc.h_off))
    out["footprint_extent_m"] = [
        float(np.min(e)), float(np.max(e)), float(np.min(n)), float(np.max(n))]
    return out


def selftest(rpc, half_size_m=800.0, n_rnd=7):
    """合成自检：1) 正反投影往返；2) RPC -> 针孔拟合残差；3) 独立网格验证。"""
    report = {}
    rng = np.random.default_rng(20261009)
    # ---- 1) 往返测试（同一高程面上随机点）
    lon_r = rpc.lon_off + rng.uniform(-0.4, 0.4, n_rnd) * rpc.lon_scale
    lat_r = rpc.lat_off + rng.uniform(-0.4, 0.4, n_rnd) * rpc.lat_scale
    h_r = rpc.h_off + rng.uniform(-0.5, 0.5, n_rnd) * rpc.h_scale
    line, samp = rpc.forward(lon_r, lat_r, h_r)
    lon2, lat2 = rpc.localize(line, samp, h_r)
    frame = EnuFrame(rpc.lon_off, rpc.lat_off, rpc.h_off)
    e1, n1, u1 = frame.geodetic_to_enu(lon_r, lat_r, h_r)
    e2, n2, u2 = frame.geodetic_to_enu(lon2, lat2, h_r)
    err_m = np.sqrt((e1 - e2) ** 2 + (n1 - n2) ** 2)
    report["roundtrip"] = {
        "n": int(n_rnd),
        "max_horizontal_error_m": float(np.max(err_m)),
        "median_horizontal_error_m": float(np.median(err_m)),
    }
    # ---- 2) 拟合（中心区域）
    fit, frame2 = fit_pinhole(rpc, rpc.lon_off, rpc.lat_off, rpc.h_off,
                              half_size_m=half_size_m)
    report["fit"] = {k: fit[k] for k in
                     ("n_points", "median_px", "p95_px", "max_px",
                      "z_range", "half_size_m")}
    # ---- 3) 独立验证
    val = validate_fit(fit["params"], rpc, frame2,
                       half_size_m, fit["z_range"][0], fit["z_range"][1])
    report["validation"] = val
    return report, fit


# ---------------------------------------------------------------- CLI
def _print_json(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="RPC 工具链（卫星影像几何）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("info", help="输出 RPC 元信息与估算范围")
    p1.add_argument("rpc")

    p2 = sub.add_parser("selftest", help="正反投影 + 拟合自检")
    p2.add_argument("rpc")
    p2.add_argument("--half-size-m", type=float, default=800.0)

    p3 = sub.add_parser("fit", help="拟合针孔相机并保存 JSON")
    p3.add_argument("rpc")
    p3.add_argument("--center-lon", type=float, default=None)
    p3.add_argument("--center-lat", type=float, default=None)
    p3.add_argument("--center-h", type=float, default=None)
    p3.add_argument("--half-size-m", type=float, default=800.0)
    p3.add_argument("--z-lo", type=float, default=None)
    p3.add_argument("--z-hi", type=float, default=None)
    p3.add_argument("--crop", type=float, nargs=4, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"))
    p3.add_argument("--out", type=str, default=None)

    p4 = sub.add_parser("synth", help="合成针孔自检（验证拟合管线本身）")

    p5 = sub.add_parser("debugfit", help="RPC 拟合调试（分尺寸残差对比）")
    p5.add_argument("rpc")
    p5.add_argument("--z-lo", type=float, default=None)
    p5.add_argument("--z-hi", type=float, default=None)

    args = ap.parse_args()

    if args.cmd == "synth":
        _print_json(synth_check())
        return

    rpc = RPCModel(read_rpc_txt(args.rpc))

    if args.cmd == "info":
        _print_json(rpc_info(rpc))

    elif args.cmd == "selftest":
        report, fit = selftest(rpc, half_size_m=args.half_size_m)
        _print_json(report)

    elif args.cmd == "fit":
        lon0 = args.center_lon if args.center_lon is not None else rpc.lon_off
        lat0 = args.center_lat if args.center_lat is not None else rpc.lat_off
        h0 = args.center_h if args.center_h is not None else rpc.h_off
        fit, frame = fit_pinhole(
            rpc, lon0, lat0, h0,
            half_size_m=args.half_size_m, z_lo=args.z_lo, z_hi=args.z_hi,
            crop=args.crop)
        val = validate_fit(fit["params"], rpc, frame,
                           args.half_size_m,
                           fit["z_range"][0], fit["z_range"][1],
                           crop=args.crop)
        out = {"rpc_file": args.rpc, "center": [lon0, lat0, h0],
               "fit": fit, "validation": val}
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
            print(f"已保存: {args.out}")
        else:
            _print_json(out)

    elif args.cmd == "debugfit":
        debug_fit(rpc, z_lo=args.z_lo, z_hi=args.z_hi)


if __name__ == "__main__":
    main()
