#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Add/Fill placeholder columns for Day 2 replay

Usage (PowerShell):
    pip install pandas pyarrow numpy
    # 仅把 imu_motion 的 NaN 填 0，并在列缺失时创建
    python experiments\day2\add_placeholders.py --parquet data\interim\s10_run.parquet `
      --out data\interim\s10_run_fixed.parquet --imu-motion 0 --fill-existing

    # 如果需要给 sto2/ipg 也设定常数（例如 sto2=70）
    python experiments\day2\add_placeholders.py --parquet data\interim\s10_run.parquet `
      --out data\interim\s10_run_fixed.parquet --imu-motion 0 --sto2-const 70 --ipg-const 0 `
      --fill-existing
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def ensure_numeric(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

def main():
    ap = argparse.ArgumentParser(description="Add/Fill placeholder columns for Day 2 replay")
    ap.add_argument("--parquet", required=True, help="Path to input parquet")
    ap.add_argument("--out", required=True, help="Path to output parquet")
    ap.add_argument("--imu-motion", type=float, default=None,
                    help="Constant for imu_motion (create if missing; fill NaN if --fill-existing)")
    ap.add_argument("--ipg-const", type=float, default=None,
                    help="Constant for ipg (create if missing; fill NaN if --fill-existing)")
    ap.add_argument("--sto2-const", type=float, default=None,
                    help="Constant for sto2 (create if missing; fill NaN if --fill-existing)")
    ap.add_argument("--fill-existing", action="store_true",
                    help="Also fill NaN in existing columns when a constant is provided")
    args = ap.parse_args()

    df = pd.read_parquet(args.parquet)

    # imu_motion
    if "imu_motion" not in df.columns:
        if args.imu_motion is not None:
            df["imu_motion"] = float(args.imu_motion)
    else:
        if args.imu_motion is not None and args.fill_existing:
            df["imu_motion"] = pd.to_numeric(df["imu_motion"], errors="coerce").fillna(float(args.imu_motion))

    # ipg
    if "ipg" not in df.columns:
        if args.ipg_const is not None:
            df["ipg"] = float(args.ipg_const)
        else:
            df["ipg"] = np.nan
    else:
        if args.ipg_const is not None and args.fill_existing:
            df["ipg"] = pd.to_numeric(df["ipg"], errors="coerce").fillna(float(args.ipg_const))

    # sto2
    if "sto2" not in df.columns:
        if args.sto2_const is not None:
            df["sto2"] = float(args.sto2_const)
        else:
            df["sto2"] = np.nan
    else:
        if args.sto2_const is not None and args.fill_existing:
            df["sto2"] = pd.to_numeric(df["sto2"], errors="coerce").fillna(float(args.sto2_const))

    ensure_numeric(df, ["ppg_pi", "ipg", "skin_temp", "imu_motion", "sto2"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"[OK] Wrote fixed parquet -> {args.out}")

if __name__ == "__main__":
    main()