#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
扫 z_flow 门槛，输出达标率表 & 热力图
用法：
  python tools/grid_sweep_threshold.py \
    --config configs/stable.yaml \
    --parquet data/interim/s10_run_fixed.parquet \
    --rounds 60 \
    --thr-start 0.05 --thr-stop 0.60 --thr-step 0.05 \
    --out-csv outputs/sweep_threshold.csv \
    --out-heatmap outputs/sweep_threshold_heatmap.png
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
        yaml=None
    with open(path,"r",encoding="utf-8") as f:
        if path.lower().endswith((".yaml",".yml")):
            if yaml is None: raise RuntimeError("请 pip install pyyaml")
            return yaml.safe_load(f)
        else:
            return json.load(f)

def _ensure_min_defaults(cfg, rd):
    obj=cfg.setdefault("objective",{}); tz=obj.setdefault("target_zone",{})
    tz.setdefault("z_flow",0.5); tz.setdefault("z_sto2",0.5)
    tz.setdefault("temp_max",36.0); tz.setdefault("motion_max",0.6)
    norm=obj.setdefault("normalization",{}); norm.setdefault("baseline_sec",int(rd))
    obj.setdefault("steady_tail_sec",10)

def _get_series(win,name):
    try:
        if hasattr(win,"columns") and name in win.columns: return win[name].to_numpy(dtype=float, copy=False)
        if hasattr(win,"get"):
            v=win.get(name,None)
            if v is not None:
                import numpy as np
                return np.asarray(v, dtype=float)
    except Exception: pass
    return None

def _z(sig, base, sr, tail):
    import numpy as np
    if sig is None: return np.nan
    sig=np.asarray(sig,dtype=float); n=sig.size
    if n<8 or np.isfinite(sig).sum()<3: return np.nan
    sr2=sr if (isinstance(sr,(int,float)) and sr>0) else None
    if sr2:
        b_end=max(1,int(base*sr2)); t_len=max(1,int(tail*sr2)); t_start=max(0,n-t_len)
    else:
        b_end=max(1,int(0.25*n)); t_start=max(0,int(0.75*n))
    basev=sig[:b_end]; tailv=sig[t_start:]
    bf=basev[np.isfinite(basev)]; tf=tailv[np.isfinite(tailv)]
    if bf.size<2 or tf.size<1: return np.nan
    sd=float(bf.std(ddof=1));
    if sd<=1e-8 or not math.isfinite(sd): return np.nan
    return float(tf.mean()-bf.mean())/sd

def success_rate_for_threshold(cfg_base, parquet, rounds, round_duration, thr):
    import copy
    cfg = copy.deepcopy(cfg_base)
    cfg["objective"]["target_zone"]["z_flow"] = float(thr)
    try:
        from cvi.device.mock import MockDevice
    except Exception as e:
        raise RuntimeError(f"未找到 MockDevice：{e}")
    ctrl=ESCController(bounds=tuple(cfg.get("bounds",{}).get("freq",[0.10,1.00])),
                       duty=float(cfg.get("control",{}).get("duty",0.5)),
                       pmax=float(cfg.get("control",{}).get("pmax",0.8)))
    device=MockDevice(parquet)
    base=int(cfg["objective"]["normalization"].get("baseline_sec",int(round_duration)))
    tail=int(cfg["objective"].get("steady_tail_sec",10))
    sigmap=cfg.get("signals",{}) or {}
    flow_col=(sigmap.get("flow") or "").strip() if isinstance(sigmap.get("flow"),str) else ""
    sr_cfg=sigmap.get("sample_rate_hz",None)
    sr=float(sr_cfg) if isinstance(sr_cfg,(int,float)) and sr_cfg>0 else getattr(device,"sample_rate_hz",None)

    hits=[]
    for _ in range(rounds):
        dec=ctrl.suggest(); device.apply(dec)
        win=device.read_window(round_duration)
        feats=compute_window_features(win, baseline_sec=base, steady_tail_sec=tail)
        if not ("z_flow" in feats and feats["z_flow"] is not None and math.isfinite(feats["z_flow"])):
            cand=[c for c in [flow_col,"ppg_pi","flow","flow_rate"] if c]
            sig=None
            for c in cand:
                sig=_get_series(win,c)
                if sig is not None: break
            feats["z_flow"]=_z(sig, base, sr, tail)
        # 只看 z_flow 门槛，in_target_zone 已经用 cfg 的门槛
        from cvi.objective.objective import in_target_zone
        in_zone=in_target_zone(feats,cfg)
        # 反馈
        from cvi.safety.safety import check_window
        safe=check_window(feats,cfg).get("safe",True)
        from cvi.objective.objective import compute_J
        J=compute_J(feats,cfg)
        hits.append(int(bool(in_zone)))
        ctrl.observe(reward=J, safe=safe)
    arr=np.asarray(hits,dtype=int)
    return arr.sum()/arr.size

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--parquet",required=True)
    ap.add_argument("--rounds",type=int,default=60)
    ap.add_argument("--round-duration",type=int,default=40)
    ap.add_argument("--thr-start",type=float,default=0.05)
    ap.add_argument("--thr-stop",type=float,default=0.60)
    ap.add_argument("--thr-step",type=float,default=0.05)
    ap.add_argument("--out-csv",default="outputs/sweep_threshold.csv")
    ap.add_argument("--out-heatmap",default="outputs/sweep_threshold_heatmap.png")
    args=ap.parse_args()

    cfg=_read_cfg(args.config); _ensure_min_defaults(cfg,args.round_duration)

    thrs = np.arange(args.thr_start, args.thr_stop+1e-9, args.thr_step)
    rates=[]
    for t in thrs:
        r=success_rate_for_threshold(cfg, args.parquet, args.rounds, args.round_duration, t)
        rates.append(r)
    rates=np.asarray(rates, dtype=float)

    # CSV
    import pandas as pd, os
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    pd.DataFrame({"z_flow_threshold": thrs, "success_rate": rates}).to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    # 热力图（1 行 N 列）
    M = rates.reshape(1, -1)
    plt.figure(figsize=(max(8, 0.4*len(thrs)), 2.8))
    plt.imshow(M, aspect="auto", vmin=0.0, vmax=1.0)
    plt.yticks([0], ["success_rate"])
    plt.xticks(np.arange(len(thrs)), [f"{x:.2f}" for x in thrs], rotation=45, ha="right")
    plt.colorbar()
    plt.title(f"Success Rate vs z_flow threshold (rounds={args.rounds})")
    plt.tight_layout(); os.makedirs(os.path.dirname(args.out_heatmap), exist_ok=True)
    plt.savefig(args.out_heatmap, dpi=160); plt.close()

    print(f"[OK] 扫描完成：{args.out_csv} / {args.out_heatmap}")

if __name__=="__main__":
    main()