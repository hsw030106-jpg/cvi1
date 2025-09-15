#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Objective & Target-Zone utilities for ESC runner.

Provides:
- compute_J(metrics: Dict[str, float], cfg: Dict) -> float
- in_target_zone(metrics: Dict[str, float], cfg: Dict) -> bool

Notes
-----
- J 的定义采取“性能分数 - 软惩罚”的思路，稳健处理 NaN。
- 性能分数来自可用的 z 指标（z_flow / z_sto2），按权重做加权平均；
  若只有一个可用，就用那个；若都不可用，J=0（并不会报错）。
- 软惩罚包含温度与体动两项（超阈值时线性扣分），不会影响 in_target_zone 的硬判定。
- 默认阈值/权重/惩罚系数都可通过 cfg 覆盖。
"""

from __future__ import annotations
import math
from typing import Dict, Optional


__all__ = ["compute_J", "in_target_zone", "compute_objective"]


# -----------------------------
# helpers
# -----------------------------
def _is_finite(x: Optional[float]) -> bool:
    return (x is not None) and (not math.isnan(x))


def _get(d: Dict, path: str, default=None):
    """
    小工具：从嵌套 dict 里用 'a.b.c' 拿取字段，缺失返回 default
    """
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _weighted_mean(vals, weights):
    """
    对于等长的 vals/weights，忽略 None/NaN 项，按权重取均值。
    若全部无效，返回 0.0。
    """
    num = 0.0
    den = 0.0
    for v, w in zip(vals, weights):
        if _is_finite(v) and _is_finite(w) and w > 0:
            num += v * w
            den += w
    if den == 0.0:
        return 0.0
    return num / den


# -----------------------------
# core: compute_J
# -----------------------------
def compute_J(metrics: Dict[str, float], cfg: Dict) -> float:
    """
    计算本回合的目标函数 J（数值越大越好）。

    J = performance(z-flow / z-sto2, 加权平均) - penalties(temp, motion)

    可配置项（均为可选，传入 cfg 后覆盖默认）：
    - objective.weights.z_flow (默认 1.0)
    - objective.weights.z_sto2 (默认 1.0)
    - objective.penalties.lambda_temp (默认 1.0)
    - objective.penalties.lambda_motion (默认 1.0)
    - objective.target_zone.temp_max (默认 36.0)
    - objective.target_zone.motion_max (默认 0.6)

    Parameters
    ----------
    metrics : 包含本回合特征的字典，如：
        {
          "z_flow": float|nan,
          "z_sto2": float|nan,
          "temp": float|nan,
          "motion": float|nan
        }
    cfg : 全局/实验配置字典（从你的 YAML/args 传入）

    Returns
    -------
    float : J 值
    """

    # ---- 取出指标
    z_flow  = metrics.get("z_flow")
    z_sto2  = metrics.get("z_sto2")
    temp    = metrics.get("temp", float("nan"))
    motion  = metrics.get("motion", float("nan"))

    # ---- 权重：若某个 z 缺失，_weighted_mean 会自动忽略
    w_flow  = float(_get(cfg, "objective.weights.z_flow", 1.0))
    w_sto2  = float(_get(cfg, "objective.weights.z_sto2", 1.0))

    perf = _weighted_mean([z_flow, z_sto2], [w_flow, w_sto2])

    # ---- 软惩罚：超过阈值才扣分
    tz_temp_max   = float(_get(cfg, "objective.target_zone.temp_max", 36.0))
    tz_motion_max = float(_get(cfg, "objective.target_zone.motion_max", 0.6))

    lam_temp   = float(_get(cfg, "objective.penalties.lambda_temp", 1.0))
    lam_motion = float(_get(cfg, "objective.penalties.lambda_motion", 1.0))

    # 超出多少，扣多少（线性）
    temp_over   = max(0.0, (temp   - tz_temp_max))   if _is_finite(temp)   else 0.0
    motion_over = max(0.0, (motion - tz_motion_max)) if _is_finite(motion) else 0.0

    penalty = lam_temp * temp_over + lam_motion * motion_over

    J = perf - penalty
    return float(J)


# -----------------------------
# core: in_target_zone  (from user-provided code, kept as-is)
# -----------------------------
def in_target_zone(metrics: Dict[str, float], cfg: Dict) -> bool:
    tz = cfg["objective"]["target_zone"]
    zst = metrics.get("z_sto2")
    zfl = metrics.get("z_flow")
    temp = metrics.get("temp", float("nan"))
    mot  = metrics.get("motion", float("nan"))

    # 有效性的判断
    has_zst = (zst is not None) and (not math.isnan(zst))
    has_zfl = (zfl is not None) and (not math.isnan(zfl))

    ok_zst = has_zst and (zst >= tz.get("z_sto2", 0.5))
    ok_zfl = has_zfl and (zfl >= tz.get("z_flow", 0.5))

    # 至少一个有效且达标，才认为 perf 满足
    ok_perf = ok_zst or ok_zfl

    # 温度/体动：如果是 NaN，则“未知”——这里按**不触发失败**处理：
    ok_t = math.isnan(temp) or (temp <= tz.get("temp_max", 36.0))
    ok_m = math.isnan(mot)  or (mot  <= tz.get("motion_max", 0.6))

    return bool(ok_perf and ok_t and ok_m)


# -----------------------------
# compatibility alias
# -----------------------------
# 某些老代码可能从外部导入 compute_objective；做一个别名以免 ImportError
def compute_objective(metrics: Dict[str, float], cfg: Dict) -> float:
    return compute_J(metrics, cfg)