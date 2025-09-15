#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
绘制“达标率曲线”（cumulative success rate across rounds）

用法示例：
  python tools/plot_success_rate.py \
    --config configs/stable.yaml \
    --parquet data/interim/s10_run_fixed.parquet \
    --rounds 30 \
    --round-duration 40 \
    --out outputs/success_rate_stable.png \
    --dump-csv outputs/detail_stable.csv
"""
import argparse
import os
import math
import numpy as np
import matplotlib.pyplot as plt

from cvi.objective.objective import compute_J, in_target_zone
from cvi.signals.features import compute_window_features
from cvi.control.esc import ESCController
from cvi.safety.safety import check_window
from cvi.data.types import Decision

def _read_cfg(path):
    import json
    try:
        import yaml
    except Exception:
        yaml = None
    with open(path, "r", encoding="utf-8") as f:
        if path.lower().endswith((".yaml", ".yml")):
            if yaml is None:
                raise RuntimeError("配置是 YAML，请 `pip install pyyaml`")
            return yaml.safe_load(f)
        else:
            return json.load(f)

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

def _get_series_from_win(win, name):
    try:
        if hasattr(win, "columns") and name in win.columns:
            return win[name].to_numpy(dtype=float, copy=False)
        if hasattr(win, "get"):
            v = win.get(name, None)
            if v is not None:
                import numpy as np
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
    if n < 8 or np.isfinite(sig).sum() < 3:
        return np.nan
    sr = sample_rate if (isinstance(sample_rate, (int, float)) and sample_rate > 0) else None
    if sr:
        b_end = max(1, int(baseline_sec * sr))
        t_len = max(1, int(tail_sec * sr))
        t_start = max(0, n - t_len)
    else:
        b_end = max(1, int(0.25 * n))
        t_start = max(0, int(0.75 * n))
    base = sig[:b_end]; tail = sig[t_start:]
    base_f = base[np.isfinite(base)]; tail_f = tail[np.isfinite(tail)]
    if base_f.size < 2 or tail_f.size < 1:
        return np.nan
    sd_b = float(base_f.std(ddof=1))
    if sd_b <= 1e-8 or not math.isfinite(sd_b):
        return np.nan
    mu_b = float(base_f.mean()); mu_t = float(tail_f.mean())
    return (mu_t - mu_b) / sd_b

def run_rounds_and_collect(cfg, parquet, rounds, round_duration):
    try:
        from cvi.device.mock import MockDevice
    except Exception as e:
        raise RuntimeError(f"未找到 MockDevice，请确认 cvi.device.mock 可用：{e}")

    freq_bounds = tuple(cfg.get("bounds", {}).get("freq", [0.10, 1.00]))
    duty = float(cfg.get("control", {}).get("duty", 0.5))
    pmax = float(cfg.get("control", {}).get("pmax", 0.8))
    ctrl = ESCController(bounds=freq_bounds, duty=duty, pmax=pmax)

    device = MockDevice(parquet)

    base = int(cfg["objective"]["normalization"].get("baseline_sec", int(round_duration)))
    tail = int(cfg["objective"].get("steady_tail_sec", 10))

    sigmap = cfg.get("signals", {}) or {}
    flow_col = (sigmap.get("flow") or "").strip() if isinstance(sigmap.get("flow"), str) else ""
    sto2_col = (sigmap.get("sto2") or "").strip() if isinstance(sigmap.get("sto2"), str) else ""
    sr_cfg = sigmap.get("sample_rate_hz", None)
    sr = float(sr_cfg) if isinstance(sr_cfg, (int, float)) and sr_cfg > 0 else getattr(device, "sample_rate_hz", None)

    in_targets = []
    J_values = []
    zflows = []

    for _ in range(rounds):
        dec: Decision = ctrl.suggest()
        device.apply(dec)
        win = device.read_window(round_duration)

        feats = compute_window_features(win, baseline_sec=base, steady_tail_sec=tail)

        try:
            need_flow = ("z_flow" not in feats) or (feats.get("z_flow") is None) \
                        or (isinstance(feats.get("z_flow"), float) and math.isnan(feats.get("z_flow")))
            if need_flow:
                cand_flow = [c for c in [flow_col, "ppg_pi", "flow", "flow_rate"] if c]
                sig = None
                for c in cand_flow:
                    sig = _get_series_from_win(win, c)
                    if sig is not None:
                        break
                feats["z_flow"] = _compute_simple_z(sig, baseline_sec=base, sample_rate=sr, tail_sec=tail)

            need_sto2 = ("z_sto2" not in feats) or (feats.get("z_sto2") is None) \
                        or (isinstance(feats.get("z_sto2"), float) and math.isnan(feats.get("z_sto2")))
            if need_sto2:
                cand_sto2 = [c for c in [sto2_col, "sto2", "StO2", "so2"] if c]
                sig2 = None
                for c in cand_sto2:
                    sig2 = _get_series_from_win(win, c)
                    if sig2 is not None:
                        break
                feats["z_sto2"] = _compute_simple_z(sig2, baseline_sec=base, sample_rate=sr, tail_sec=tail)
        except Exception:
            pass

        in_zone = in_target_zone(feats, cfg)
        safe_info = check_window(feats, cfg)
        J = compute_J(feats, cfg)

        in_targets.append(bool(in_zone))
        J_values.append(float(J))
        zf = feats.get("z_flow")
        zflows.append(float(zf) if zf is not None else np.nan)

        ctrl.observe(reward=J, safe=safe_info.get("safe", True))

    return np.array(in_targets, dtype=bool), np.array(J_values, dtype=float), np.array(zflows, dtype=float)

def plot_success_rate(in_targets, out_path, title="Cumulative Success Rate (in_target)", dpi=140):
    rounds = len(in_targets)
    x = np.arange(1, rounds + 1)
    cum_hits = np.cumsum(in_targets.astype(int))
    cum_rate = cum_hits / x

    plt.figure(figsize=(8, 4.5))
    plt.plot(x, cum_rate, linewidth=2)
    plt.ylim(0.0, 1.0)
    plt.xlabel("Round")
    plt.ylabel("Cumulative Success Rate")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML/JSON 配置路径")
    ap.add_argument("--parquet", required=True, help="数据 parquet 路径")
    ap.add_argument("--rounds", type=int, default=30, help="回合数（默认 30）")
    ap.add_argument("--round-duration", type=int, default=40, help="每回合窗口秒数（默认 40s）")
    ap.add_argument("--out", default="outputs/success_rate.png", help="输出图片路径")
    ap.add_argument("--dump-csv", default="", help="可选：导出每轮明细到 CSV")
    args = ap.parse_args()

    cfg = _read_cfg(args.config)
    _ensure_min_defaults(cfg, args.round_duration)

    in_targets, J_vals, zflows = run_rounds_and_collect(cfg, args.parquet, args.rounds, args.round_duration)

    title = f"Cumulative Success Rate — rounds={args.rounds}"
    plot_success_rate(in_targets, args.out, title=title, dpi=160)

    hit_cnt = int(in_targets.sum())
    rate = hit_cnt / max(1, len(in_targets))
    print(f"[OK] 图已保存：{args.out}")
    print(f"达标回合：{hit_cnt}/{len(in_targets)}  （达标率 {rate:.0%}）")

    if args.dump_csv:
        try:
            import pandas as pd
            df = pd.DataFrame({
                "round": np.arange(1, len(in_targets)+1),
                "in_target": in_targets.astype(int),
                "J": J_vals,
                "z_flow": zflows,
                "cum_success": np.cumsum(in_targets.astype(int)),
                "cum_rate": np.cumsum(in_targets.astype(int)) / np.arange(1, len(in_targets)+1),
            })
            os.makedirs(os.path.dirname(args.dump_csv), exist_ok=True)
            df.to_csv(args.dump_csv, index=False, encoding="utf-8-sig")
            print(f"[OK] 明细已导出：{args.dump_csv}")
        except Exception as e:
            print(f"[WARN] 导出 CSV 失败：{e}")

if __name__ == "__main__":
    main()