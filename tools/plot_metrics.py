#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多指标绘图：J曲线 / z_flow与门槛 / 滑动达标率，并导出逐轮明细
用法示例：
  python tools/plot_metrics.py \
    --config configs/showcase.yaml \
    --parquet data/interim/s10_run_fixed.parquet \
    --rounds 30 \
    --round-duration 40 \
    --outdir outputs/plots \
    --dump-csv outputs/detail_showcase.csv \
    --moving-k 5
"""
import argparse, os, math
import numpy as np
import matplotlib.pyplot as plt

from cvi.objective.objective import compute_J, in_target_zone
from cvi.signals.features import compute_window_features
from cvi.safety.safety import check_window
from cvi.control.esc import ESCController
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
                raise RuntimeError("配置是 YAML，请 pip install pyyaml")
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
    sr = sample_rate if (isinstance(sample_rate, (int,float)) and sample_rate>0) else None
    if sr:
        b_end = max(1, int(baseline_sec*sr))
        t_len = max(1, int(tail_sec*sr))
        t_start = max(0, n - t_len)
    else:
        b_end = max(1, int(0.25*n))
        t_start = max(0, int(0.75*n))
    base = sig[:b_end]; tail = sig[t_start:]
    base_f = base[np.isfinite(base)]; tail_f = tail[np.isfinite(tail)]
    if base_f.size < 2 or tail_f.size < 1: return np.nan
    sd_b = float(base_f.std(ddof=1))
    if sd_b <= 1e-8 or not math.isfinite(sd_b): return np.nan
    mu_b = float(base_f.mean()); mu_t = float(tail_f.mean())
    return (mu_t - mu_b)/sd_b

def run_rounds(cfg, parquet, rounds, round_duration):
    try:
        from cvi.device.mock import MockDevice
    except Exception as e:
        raise RuntimeError(f"未找到 MockDevice：{e}")
    ctrl = ESCController(
        bounds=tuple(cfg.get("bounds", {}).get("freq", [0.10, 1.00])),
        duty=float(cfg.get("control", {}).get("duty", 0.5)),
        pmax=float(cfg.get("control", {}).get("pmax", 0.8)),
    )
    device = MockDevice(parquet)
    base = int(cfg["objective"]["normalization"].get("baseline_sec", int(round_duration)))
    tail = int(cfg["objective"].get("steady_tail_sec", 10))
    sigmap = cfg.get("signals", {}) or {}
    flow_col = (sigmap.get("flow") or "").strip() if isinstance(sigmap.get("flow"), str) else ""
    sto2_col = (sigmap.get("sto2") or "").strip() if isinstance(sigmap.get("sto2"), str) else ""
    sr_cfg = sigmap.get("sample_rate_hz", None)
    sr = float(sr_cfg) if isinstance(sr_cfg,(int,float)) and sr_cfg>0 else getattr(device,"sample_rate_hz",None)
    tz = cfg["objective"]["target_zone"]

    rows = []
    for r in range(1, rounds+1):
        dec: Decision = ctrl.suggest()
        device.apply(dec)
        win = device.read_window(round_duration)
        feats = compute_window_features(win, baseline_sec=base, steady_tail_sec=tail)
        # 回填
        try:
            if not ("z_flow" in feats and feats["z_flow"] is not None and math.isfinite(feats["z_flow"])):
                cand_flow = [c for c in [flow_col,"ppg_pi","flow","flow_rate"] if c]
                sig = None
                for c in cand_flow:
                    sig = _get_series_from_win(win, c)
                    if sig is not None: break
                feats["z_flow"] = _compute_simple_z(sig, base, sr, tail)
            if not ("z_sto2" in feats and feats["z_sto2"] is not None and math.isfinite(feats["z_sto2"])):
                cand_sto2 = [c for c in [sto2_col,"sto2","StO2","so2"] if c]
                sig2 = None
                for c in cand_sto2:
                    sig2 = _get_series_from_win(win, c)
                    if sig2 is not None: break
                feats["z_sto2"] = _compute_simple_z(sig2, base, sr, tail)
        except Exception:
            pass
        in_zone = in_target_zone(feats, cfg)
        safe_info = check_window(feats, cfg)
        J = compute_J(feats, cfg)
        rows.append({
            "round": r,
            "J": float(J),
            "in_target": int(bool(in_zone)),
            "z_flow": float(feats.get("z_flow")) if feats.get("z_flow") is not None else np.nan,
            "z_sto2": float(feats.get("z_sto2")) if feats.get("z_sto2") is not None else np.nan,
            "temp": feats.get("temp"),
            "motion": feats.get("motion"),
            "z_flow_threshold": tz.get("z_flow", 0.5),
        })
        ctrl.observe(reward=J, safe=safe_info.get("safe", True))
    return rows

def moving_rate(binary_arr, k):
    arr = np.asarray(binary_arr, dtype=float)
    n = arr.size
    if k <= 0 or k > n: k = max(1, min(5, n))
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        s = max(0, i-k+1)
        out[i] = np.mean(arr[s:i+1])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--round-duration", type=int, default=40)
    ap.add_argument("--outdir", default="outputs/plots")
    ap.add_argument("--dump-csv", default="")
    ap.add_argument("--moving-k", type=int, default=5)
    args = ap.parse_args()

    cfg = _read_cfg(args.config)
    _ensure_min_defaults(cfg, args.round_duration)

    rows = run_rounds(cfg, args.parquet, args.rounds, args.round_duration)

    import pandas as pd
    df = pd.DataFrame(rows)
    df["cum_hits"] = df["in_target"].cumsum()
    df["cum_rate"] = df["cum_hits"] / df["round"]
    df["moving_rate"] = moving_rate(df["in_target"].values, args.moving_k)

    os.makedirs(args.outdir, exist_ok=True)

    # 图1：J曲线
    plt.figure(figsize=(8,4.5))
    plt.plot(df["round"], df["J"], linewidth=2)
    plt.xlabel("Round"); plt.ylabel("J")
    plt.title(f"J vs Round (rounds={args.rounds})")
    plt.grid(True, linestyle="--", alpha=0.5)
    p1 = os.path.join(args.outdir, "J_curve.png")
    plt.tight_layout(); plt.savefig(p1, dpi=160); plt.close()

    # 图2：z_flow 与门槛
    thr = float(df["z_flow_threshold"].iloc[0]) if "z_flow_threshold" in df.columns else 0.5
    plt.figure(figsize=(8,4.5))
    plt.plot(df["round"], df["z_flow"], linewidth=2, label="z_flow")
    # 水平线（门槛）
    import numpy as np
    plt.plot(df["round"], np.full_like(df["round"].values, thr, dtype=float), linestyle="--", linewidth=1.5, label=f"threshold={thr:.2f}")
    plt.xlabel("Round"); plt.ylabel("z_flow")
    plt.title(f"z_flow vs Round (threshold {thr:.2f})")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    p2 = os.path.join(args.outdir, "zflow_with_threshold.png")
    plt.tight_layout(); plt.savefig(p2, dpi=160); plt.close()

    # 图3：滑动达标率
    plt.figure(figsize=(8,4.5))
    plt.plot(df["round"], df["moving_rate"], linewidth=2)
    plt.ylim(0,1)
    plt.xlabel("Round"); plt.ylabel(f"Moving Success Rate (k={args.moving_k})")
    plt.title(f"Moving Success Rate (rounds={args.rounds}, k={args.moving_k})")
    plt.grid(True, linestyle="--", alpha=0.5)
    p3 = os.path.join(args.outdir, f"moving_success_rate_k{args.moving_k}.png")
    plt.tight_layout(); plt.savefig(p3, dpi=160); plt.close()

    if args.dump_csv:
        os.makedirs(os.path.dirname(args.dump_csv), exist_ok=True)
        df.to_csv(args.dump_csv, index=False, encoding="utf-8-sig")

    hit_cnt = int(df["in_target"].sum()); rate = hit_cnt/args.rounds
    print(f"[OK] 输出：\n  {p1}\n  {p2}\n  {p3}")
    if args.dump_csv:
        print(f"  {args.dump_csv}")
    print(f"达标回合：{hit_cnt}/{args.rounds} （达标率 {rate:.0%}）")

if __name__ == "__main__":
    main()