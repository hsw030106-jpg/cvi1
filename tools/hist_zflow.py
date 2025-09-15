#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
z_flow 分布直方图
用法：
  python tools/hist_zflow.py \
    --config configs/showcase.yaml \
    --parquet data/interim/s10_run_fixed.parquet \
    --rounds 200 \
    --out outputs/zflow_hist_showcase.png
"""
import argparse, os, math
import numpy as np
import matplotlib.pyplot as plt

from cvi.objective.objective import compute_J, in_target_zone
from cvi.signals.features import compute_window_features
from cvi.control.esc import ESCController

def _read_cfg(path):
    import json
    try:
        import yaml
    except Exception:
        yaml = None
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

def _get_series(win, name):
    try:
        if hasattr(win,"columns") and name in win.columns: return win[name].to_numpy(dtype=float, copy=False)
        if hasattr(win,"get"):
            v=win.get(name,None)
            if v is not None:
                import numpy as np
                return np.asarray(v,dtype=float)
    except Exception: pass
    return None

def _z(sig, base, sr, tail):
    import numpy as np
    if sig is None: return np.nan
    sig=np.asarray(sig,dtype=float); n=sig.size
    if n<8 or np.isfinite(sig).sum()<3: return np.nan
    sr2 = sr if (isinstance(sr,(int,float)) and sr>0) else None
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

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--parquet",required=True)
    ap.add_argument("--rounds",type=int,default=200)
    ap.add_argument("--round-duration",type=int,default=40)
    ap.add_argument("--out",default="outputs/zflow_hist.png")
    args=ap.parse_args()

    cfg=_read_cfg(args.config); _ensure_min_defaults(cfg,args.round_duration)

    try:
        from cvi.device.mock import MockDevice
    except Exception as e:
        raise RuntimeError(f"未找到 MockDevice：{e}")

    ctrl=ESCController(bounds=tuple(cfg.get("bounds",{}).get("freq",[0.10,1.00])),
                       duty=float(cfg.get("control",{}).get("duty",0.5)),
                       pmax=float(cfg.get("control",{}).get("pmax",0.8)))
    device=MockDevice(args.parquet)
    base=int(cfg["objective"]["normalization"].get("baseline_sec",int(args.round_duration)))
    tail=int(cfg["objective"].get("steady_tail_sec",10))
    sigmap=cfg.get("signals",{}) or {}
    flow_col=(sigmap.get("flow") or "").strip() if isinstance(sigmap.get("flow"),str) else ""
    sr_cfg=sigmap.get("sample_rate_hz",None)
    sr=float(sr_cfg) if isinstance(sr_cfg,(int,float)) and sr_cfg>0 else getattr(device,"sample_rate_hz",None)
    thr=float(cfg["objective"]["target_zone"].get("z_flow",0.5))

    zs=[]
    for _ in range(args.rounds):
        dec=ctrl.suggest(); device.apply(dec)
        win=device.read_window(args.round_duration)
        feats=compute_window_features(win, baseline_sec=base, steady_tail_sec=tail)
        if not ("z_flow" in feats and feats["z_flow"] is not None and math.isfinite(feats["z_flow"])):
            cand=[c for c in [flow_col,"ppg_pi","flow","flow_rate"] if c]
            sig=None
            for c in cand:
                sig=_get_series(win,c)
                if sig is not None: break
            feats["z_flow"]=_z(sig, base, sr, tail)
        zs.append(float(feats.get("z_flow")) if feats.get("z_flow") is not None else np.nan)

    arr=np.asarray(zs,dtype=float)
    arr=arr[np.isfinite(arr)]
    os.makedirs(os.path.dirname(args.out),exist_ok=True)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,4.5))
    plt.hist(arr, bins=30)
    plt.axvline(thr, linestyle="--", linewidth=1.5)
    plt.xlabel("z_flow"); plt.ylabel("Count")
    plt.title(f"z_flow Distribution (n={arr.size})")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout(); plt.savefig(args.out,dpi=160); plt.close()
    print(f"[OK] 直方图已保存：{args.out}；样本数={arr.size}")

if __name__=="__main__":
    main()