#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
诊断 Step1：为什么 J 始终为 0？
用法:
  python tools/diagnose_step1.py --config configs/2_minimal.yaml --parquet data/interim/s10_run_fixed.parquet --rounds 3
"""
import argparse
import math
import warnings

# 屏蔽 numpy 的 RuntimeWarning
warnings.filterwarnings("ignore", category=RuntimeWarning)

from cvi.objective.objective import compute_J, in_target_zone
from cvi.signals.features import compute_window_features
from cvi.safety.safety import check_window
from cvi.control.esc import ESCController
from cvi.data.types import Decision


# ------------------------
# 工具函数
# ------------------------

def _get_series_from_win(win, name):
    import numpy as np
    try:
        if hasattr(win, "columns"):
            if name in win.columns:
                return win[name].to_numpy(dtype=float, copy=False)
        if hasattr(win, "get"):
            v = win.get(name, None)
            if v is not None:
                return np.asarray(v, dtype=float)
    except Exception:
        pass
    return None


def _compute_simple_z(sig, baseline_sec, sample_rate, tail_sec):
    import numpy as np
    if sig is None:
        return np.nan

    sig = np.asarray(sig, dtype=float)
    n = sig.size
    if n < 8:
        return np.nan
    if np.isfinite(sig).sum() < 3:
        return np.nan

    sr = sample_rate if (isinstance(sample_rate, (int, float)) and sample_rate > 0) else None
    if sr:
        b_end = max(1, int(baseline_sec * sr))
        t_len = max(1, int(tail_sec * sr))
        t_start = max(0, n - t_len)
    else:
        b_end = max(1, int(0.25 * n))
        t_start = max(0, int(0.75 * n))

    base_f = sig[:b_end][np.isfinite(sig[:b_end])]
    tail_f = sig[t_start:][np.isfinite(sig[t_start:])]
    if base_f.size < 2 or tail_f.size < 1:
        return np.nan

    sd_b = float(base_f.std(ddof=1))
    if sd_b <= 1e-8 or not math.isfinite(sd_b):
        return np.nan

    mu_b = float(base_f.mean())
    mu_t = float(tail_f.mean())
    return (mu_t - mu_b) / sd_b


def _ensure_min_defaults(cfg, round_duration):
    obj = cfg.setdefault("objective", {})
    tz = obj.setdefault("target_zone", {})
    tz.setdefault("z_flow", 0.5)
    tz.setdefault("z_sto2", 0.5)
    tz.setdefault("temp_max", 36.0)
    tz.setdefault("motion_max", 0.6)

    norm = obj.setdefault("normalization", {})
    norm.setdefault("baseline_sec", int(round_duration))
    obj.setdefault("steady_tail_sec", 10)

    sfty = cfg.setdefault("safety", {})
    sfty.setdefault("temp_max", tz["temp_max"])
    sfty.setdefault("motion_max", tz["motion_max"])
    th = sfty.setdefault("thresholds", {})
    th.setdefault("temp_max", sfty["temp_max"])
    th.setdefault("motion_max", sfty["motion_max"])


# MockDevice
try:
    from cvi.device.mock import MockDevice
except Exception:
    MockDevice = None


def _read_cfg(path):
    from pathlib import Path
    import json
    try:
        import yaml
    except Exception:
        yaml = None
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        if p.suffix.lower() in (".yaml", ".yml"):
            if yaml is None:
                raise RuntimeError("配置是 YAML，请 pip install pyyaml")
            return yaml.safe_load(f)
        else:
            return json.load(f)


def _print_header(title: str):
    print("\n" + "=" * 8 + f" {title} " + "=" * 8)


def diagnose_gate_and_formula(cfg):
    tz = cfg.get("objective", {}).get("target_zone", {})
    temp_max = tz.get("temp_max", 36.0)

    feats_in = {"z_flow": 0.9, "z_sto2": 0.9, "temp": min(33.0, temp_max - 0.5), "motion": 0.0}
    feats_out = {"z_flow": 0.1, "z_sto2": 0.1, "temp": min(33.0, temp_max - 0.5), "motion": 0.0}

    J_in = compute_J(feats_in, cfg)
    J_out = compute_J(feats_out, cfg)

    _print_header("合成用例：compute_J 门控与量级")
    print("J(in target)   =", J_in)
    print("J(out target)  =", J_out)
    print("判定：", "疑似门控（out=0）" if (J_in != 0 and J_out == 0) else "可能无门控或另有问题")


def diagnose_real(cfg, parquet, rounds, round_duration=40):
    if MockDevice is None:
        raise RuntimeError("未找到 MockDevice，请确认 cvi.device.mock 可用。")

    freq_bounds = tuple(cfg.get("bounds", {}).get("freq", [0.10, 1.00]))
    ctrl = ESCController(bounds=freq_bounds,
                         duty=float(cfg.get("control", {}).get("duty", 0.5)),
                         pmax=float(cfg.get("control", {}).get("pmax", 0.8)))
    device = MockDevice(parquet)

    base = int(cfg["objective"]["normalization"].get("baseline_sec", int(round_duration)))
    tail = int(cfg["objective"].get("steady_tail_sec", 10))
    tz = cfg["objective"]["target_zone"]
    temp_max = tz.get("temp_max", 36.0)
    motion_max = tz.get("motion_max", 0.6)

    sigmap = cfg.get("signals", {}) or {}
    flow_col = (sigmap.get("flow") or "").strip() if isinstance(sigmap.get("flow"), str) else ""
    sto2_col = (sigmap.get("sto2") or "").strip() if isinstance(sigmap.get("sto2"), str) else ""
    sr_cfg = sigmap.get("sample_rate_hz", None)
    sr = float(sr_cfg) if isinstance(sr_cfg, (int, float)) and sr_cfg > 0 else getattr(device, "sample_rate_hz", None)

    _print_header(f"真实数据诊断：前 {rounds} 回合")
    told_sto2_nan_once = False
    hit_cnt = 0  # 达标计数

    for r in range(1, rounds + 1):
        dec: Decision = ctrl.suggest()
        device.apply(dec)
        win = device.read_window(round_duration)

        if r == 1:
            print(">>> type(win):", type(win))
            try:
                print(">>> win.columns:", list(win.columns)[:80])
            except Exception:
                if hasattr(win, "keys"):
                    print(">>> win.keys:", list(win.keys())[:80])

        feats = compute_window_features(win, baseline_sec=base, steady_tail_sec=tail)

        try:
            need_flow = ("z_flow" not in feats) or (feats.get("z_flow") is None) or (isinstance(feats.get("z_flow"), float) and math.isnan(feats.get("z_flow")))
            if need_flow:
                cand_flow = [c for c in [flow_col, "ppg_pi", "flow", "flow_rate"] if c]
                sig = None
                for c in cand_flow:
                    sig = _get_series_from_win(win, c)
                    if sig is not None:
                        break
                feats["z_flow"] = _compute_simple_z(sig, baseline_sec=base, sample_rate=sr, tail_sec=tail)

            need_sto2 = ("z_sto2" not in feats) or (feats.get("z_sto2") is None) or (isinstance(feats.get("z_sto2"), float) and math.isnan(feats.get("z_sto2")))
            if need_sto2:
                cand_sto2 = [c for c in [sto2_col, "sto2", "StO2", "so2"] if c]
                sig2 = None
                for c in cand_sto2:
                    sig2 = _get_series_from_win(win, c)
                    if sig2 is not None:
                        break
                feats["z_sto2"] = _compute_simple_z(sig2, baseline_sec=base, sample_rate=sr, tail_sec=tail)
                if (r == 1) and (not told_sto2_nan_once):
                    import numpy as np
                    arr = _get_series_from_win(win, sto2_col or "sto2")
                    if arr is not None and (np.isfinite(arr).sum() == 0):
                        print(">>> 提示：当前窗口 sto2 全为 NaN，已跳过 z_sto2 的有效计算（返回 NaN）。")
                        told_sto2_nan_once = True
        except Exception:
            pass

        in_zone = in_target_zone(feats, cfg)
        safe_info = check_window(feats, cfg)
        J = compute_J(feats, cfg)

        if in_zone:
            hit_cnt += 1

        print(f"[Round {r}] J={J:.4f}  in_target={in_zone}  safe={safe_info.get('safe')}  reason={safe_info.get('reason')}")
        print(f"          z_flow={feats.get('z_flow')} (>= {tz.get('z_flow', 0.5)}), "
              f"z_sto2={feats.get('z_sto2')} (>= {tz.get('z_sto2', 0.5)}), "
              f"temp={feats.get('temp')} (<= {temp_max}), motion={feats.get('motion')} (<= {motion_max})")

        ctrl.observe(reward=J, safe=safe_info.get("safe", True))

    # 循环结束后，打印达标统计
    print(f">>> 达标回合：{hit_cnt}/{rounds} （达标率 {hit_cnt/rounds:.0%}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--round-duration", type=int, default=40)
    args = ap.parse_args()

    cfg = _read_cfg(args.config)
    _ensure_min_defaults(cfg, args.round_duration)

    diagnose_gate_and_formula(cfg)
    diagnose_real(cfg, args.parquet, args.rounds, args.round_duration)


if __name__ == "__main__":
    main()