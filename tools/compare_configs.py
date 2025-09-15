#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
双配置对比：累计达标率曲线
用法：
  python tools/compare_configs.py \
    --config-a configs/stable.yaml \
    --config-b configs/showcase.yaml \
    --parquet data/interim/s10_run_fixed.parquet \
    --rounds 30 \
    --out outputs/compare_stable_vs_showcase.png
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
        if path.lower().endswith((".yaml",".yml")):
            if yaml is None:
                raise RuntimeError("请 pip install pyyaml")
            return yaml.safe_load(f)
        else:
            return json.load(f)

def _ensure_min_defaults(cfg, round_duration):
    obj = cfg.setdefault("objective", {})
    tz = obj.setdefault("target_zone", {})
    tz.setdefault("z_flow", 0.5); tz.setdefault("z_sto2", 0.5)
    tz.setdefault("temp_max", 36.0); tz.setdefault("motion_max", 0.6)
    norm = obj.setdefault("normalization", {}); norm.setdefault("baseline_sec", int(round_duration))
    obj.setdefault("steady_tail_sec", 10)
    sfty = cfg.setdefault("safety", {})
    sfty.setdefault("temp_max", tz["temp_max"]); sfty.setdefault("motion_max", tz["motion_max"])
    th = sfty.setdefault("thresholds", {})
    th.setdefault("temp_max", sfty["temp_max"]); th.setdefault("motion_max", sfty["motion_max"])

def _get_series_from_win(win, name):
    try:
        if hasattr(win,"columns") and name in win.columns: return win[name].to_numpy(dtype=float, copy=False)
        if hasattr(win,"get"):
            v = win.get(name, None)
            if v is not None:
                import numpy as np
                return np.asarray(v, dtype=float)
    except Exception:
        pass
    return None

def _compute_simple_z(sig, baseline_sec, sample_rate, tail_sec):
    import numpy as np
    if sig is None: return np.nan
    sig = np.asarray(sig, dtype=float)
    n = sig.size
    if n<8 or np.isfinite(sig).sum()<3: return np.nan
    sr = sample_rate if (isinstance(sample_rate,(int,float)) and sample_rate>0) else None
    if sr:
        b_end=max(1,int(baseline_sec*sr)); t_len=max(1,int(tail_sec*sr)); t_start=max(0,n-t_len)
    else:
        b_end=max(1,int(0.25*n)); t_start=max(0,int(0.75*n))
    base=sig[:b_end]; tail=sig[t_start:]
    base_f=base[np.isfinite(base)]; tail_f=tail[np.isfinite(tail)]
    if base_f.size<2 or tail_f.size<1: return np.nan
    sd_b=float(base_f.std(ddof=1))
    if sd_b<=1e-8 or not math.isfinite(sd_b): return np.nan
    mu_b=float(base_f.mean()); mu_t=float(tail_f.mean())
    return (mu_t-mu_b)/sd_b

def run_cfg(cfg, parquet, rounds, round_duration):
    try:
        from cvi.device.mock import MockDevice
    except Exception as e:
        raise RuntimeError(f"未找到 MockDevice：{e}")
    ctrl = ESCController(
        bounds=tuple(cfg.get("bounds",{}).get("freq",[0.10,1.00])),
        duty=float(cfg.get("control",{}).get("duty",0.5)),
        pmax=float(cfg.get("control",{}).get("pmax",0.8)),
    )
    device = MockDevice(parquet)
    base = int(cfg["objective"]["normalization"].get("baseline_sec", int(round_duration)))
    tail = int(cfg["objective"].get("steady_tail_sec", 10))
    sigmap = cfg.get("signals",{}) or {}
    flow_col = (sigmap.get("flow") or "").strip() if isinstance(sigmap.get("flow"), str) else ""
    sto2_col = (sigmap.get("sto2") or "").strip() if isinstance(sigmap.get("sto2"), str) else ""
    sr_cfg = sigmap.get("sample_rate_hz", None)
    sr = float(sr_cfg) if isinstance(sr_cfg,(int,float)) and sr_cfg>0 else getattr(device,"sample_rate_hz",None)

    hits=[]
    for _ in range(rounds):
        dec: Decision = ctrl.suggest()
        device.apply(dec)
        win = device.read_window(round_duration)
        feats = compute_window_features(win, baseline_sec=base, steady_tail_sec=tail)
        # 回填
        try:
            if not ("z_flow" in feats and feats["z_flow"] is not None and math.isfinite(feats["z_flow"])):
                cand_flow=[c for c in [flow_col,"ppg_pi","flow","flow_rate"] if c]
                sig=None
                for c in cand_flow:
                    sig=_get_series_from_win(win, c)
                    if sig is not None: break
                feats["z_flow"]=_compute_simple_z(sig, base, sr, tail)
            if not ("z_sto2" in feats and feats["z_sto2"] is not None and math.isfinite(feats["z_sto2"])):
                cand_sto2=[c for c in [sto2_col,"sto2","StO2","so2"] if c]
                sig2=None
                for c in cand_sto2:
                    sig2=_get_series_from_win(win, c)
                    if sig2 is not None: break
                feats["z_sto2"]=_compute_simple_z(sig2, base, sr, tail)
        except Exception:
            pass
        in_zone = in_target_zone(feats, cfg)
        safe = check_window(feats, cfg).get("safe", True)
        J = compute_J(feats, cfg)
        hits.append(int(bool(in_zone)))
        ctrl.observe(reward=J, safe=safe)
    arr = np.asarray(hits, dtype=int)
    cum = np.cumsum(arr)/np.arange(1,arr.size+1)
    return cum, arr.sum()/arr.size

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-a", required=True)
    ap.add_argument("--config-b", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--round-duration", type=int, default=40)
    ap.add_argument("--out", default="outputs/compare.png")
    args = ap.parse_args()

    cfgA=_read_cfg(args.config_a); _ensure_min_defaults(cfgA, args.round_duration)
    cfgB=_read_cfg(args.config_b); _ensure_min_defaults(cfgB, args.round_duration)

    cumA, rateA = run_cfg(cfgA, args.parquet, args.rounds, args.round_duration)
    cumB, rateB = run_cfg(cfgB, args.parquet, args.rounds, args.round_duration)

    x = np.arange(1, args.rounds+1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.figure(figsize=(8,4.5))
    plt.plot(x, cumA, linewidth=2, label=os.path.basename(args.config_a))
    plt.plot(x, cumB, linewidth=2, label=os.path.basename(args.config_b))
    plt.ylim(0,1)
    plt.xlabel("Round"); plt.ylabel("Cumulative Success Rate")
    plt.title(f"Compare Cumulative Success Rate (rounds={args.rounds})")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout(); plt.savefig(args.out, dpi=160); plt.close()
    print(f"[OK] 图已保存：{args.out}")
    print(f"最终达标率：{os.path.basename(args.config_a)} = {rateA:.0%}；{os.path.basename(args.config_b)} = {rateB:.0%}")

if __name__ == "__main__":
    main()