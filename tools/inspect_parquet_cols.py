#!/usr/bin/env python
# -*- coding: utf-8 -*-
import sys
import pandas as pd

def main(path):
    df = pd.read_parquet(path)
    print("Rows:", len(df))
    print("Columns ({}):".format(len(df.columns)))
    for c in df.columns:
        s = df[c]
        try:
            nz = s.notna().mean()
        except Exception:
            nz = float('nan')
        print(f"  - {c}   dtype={s.dtype}   not-NaN={nz:.1%}")

    # 若时间轴列存在，打印前后几行时间和取样间隔的粗估
    time_candidates = [c for c in df.columns if str(c).lower() in ("t","time","timestamp","ts")]
    if time_candidates:
        tcol = time_candidates[0]
        print("\nTime column guess:", tcol)
        print(df[[tcol]].head(3))
        print(df[[tcol]].tail(3))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/inspect_parquet_cols.py <path>")
        sys.exit(2)
    main(sys.argv[1])