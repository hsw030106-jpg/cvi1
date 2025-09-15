#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Day 2 - Data & Replay Readiness Check

Usage (PowerShell):
    pip install pandas pyarrow numpy
    python 2_check_readiness.py --parquet data\interim\s10_run.parquet --out data\reports\day2_readiness

What it does:
  - 验证必须列 / 可选列是否存在
  - 计算缺失比例，输出 readiness_summary.csv
  - 生成可读报告 readiness_report.txt（含 PASS/FAIL）
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np


# 必须与可选列（可按需调整）
REQUIRED = ["ppg_pi", "skin_temp"]
OPTIONAL = ["ipg", "imu_motion", "sto2"]


def _read_parquet(p: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(p)
    except Exception as e:
        raise SystemExit(f"[ERROR] Failed to read parquet: {p}\n{e}")


def _make_missing_summary(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    miss = df[cols].isna().sum().rename("missing_count").to_frame()
    miss["rows"] = len(df)
    miss["missing_ratio"] = (miss["missing_count"] / miss["rows"]).round(4)
    return miss


def _timestamp_sanity(df: pd.DataFrame):
    """返回 (ok: bool, notes: str)"""
    if "timestamp" not in df.columns:
        return False, "No 'timestamp' column; replay will use row index as seconds."
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    if ts.isna().all():
        return False, "'timestamp' is non-numeric; replay will fall back to row index."
    # 轻度检查是否基本单调（不严格）
    diffs = ts.diff().dropna()
    nonpos_ratio = float((diffs <= 0).mean()) if len(diffs) else 0.0
    if nonpos_ratio > 0.2:
        return False, f"'timestamp' not roughly increasing (non-positive diffs ratio={nonpos_ratio:.2f})."
    return True, "OK"


def build_report_text(
    in_path: Path,
    df: pd.DataFrame,
    missing_required: list,
    present_optional: list,
    missing_optional: list,
    miss_table: pd.DataFrame,
    timestamp_ok: bool,
    timestamp_note: str,
    hard_fail: list,
    warn: list,
) -> str:
    lines = []
    lines.append("=== Day 2 Readiness Report ===")
    lines.append(f"Input: {in_path}")
    lines.append(f"Rows: {len(df)}, Columns: {len(df.columns)}")
    lines.append("")
    lines.append(f"Required columns: {REQUIRED}")
    lines.append(f"Optional  columns: {OPTIONAL}")
    lines.append(f"Present optional:  {present_optional}")
    lines.append(f"Missing optional:  {missing_optional}")
    lines.append("")
    lines.append("Missing ratios (see readiness_summary.csv for details):")
    lines.append(str(miss_table))
    lines.append("")
    lines.append(f"Timestamp sanity: {'OK' if timestamp_ok else 'Needs attention'}")
    lines.append(f"  Note: {timestamp_note}")
    lines.append("")
    status = "PASS" if not hard_fail else "FAIL"
    lines.append(f"STATUS: {status}")
    if hard_fail:
        lines.append("Hard Fail Reasons:")
        for x in hard_fail:
            lines.append(f"- {x}")
    if warn:
        lines.append("Warnings:")
        for x in warn:
            lines.append(f"- {x}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Day 2 - Data & Replay Readiness Check")
    parser.add_argument("--parquet", required=True, help="Path to input parquet")
    parser.add_argument("--out", required=True, help="Output directory for readiness artifacts")
    args = parser.parse_args()

    in_path = Path(args.parquet)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    df = _read_parquet(in_path)
    cols = set(df.columns)

    # 1) 列存在性检查
    missing_required = [c for c in REQUIRED if c not in cols]
    present_optional = [c for c in OPTIONAL if c in cols]
    missing_optional = [c for c in OPTIONAL if c not in cols]

    # 2) 缺失比例表
    check_cols = [c for c in REQUIRED + OPTIONAL if c in cols]
    if not check_cols:  # 极端情况
        raise SystemExit("[ERROR] No required/optional columns found in the parquet.")
    miss_table = _make_missing_summary(df, check_cols)

    # 3) 规则与判定
    hard_fail = []
    warn = []

    if missing_required:
        hard_fail.append(f"Missing required columns: {missing_required}")
    else:
        # 必须列的缺失率阈值（可调）
        for c in REQUIRED:
            ratio = float(miss_table.loc[c, "missing_ratio"]) if c in miss_table.index else 1.0
            if ratio > 0.05:
                hard_fail.append(f"Required column '{c}' too many missing values (ratio={ratio:.2%} > 5%).")

    if missing_optional:
        warn.append(f"Optional columns absent (OK to proceed, but features reduced): {missing_optional}")

    # 4) 时间戳检查（非硬性）
    timestamp_ok, timestamp_note = _timestamp_sanity(df)
    if not timestamp_ok:
        warn.append(timestamp_note)

    # 5) 输出文件
    miss_table.to_csv(outdir / "readiness_summary.csv", encoding="utf-8")
    report_text = build_report_text(
        in_path=in_path,
        df=df,
        missing_required=missing_required,
        present_optional=present_optional,
        missing_optional=missing_optional,
        miss_table=miss_table,
        timestamp_ok=timestamp_ok,
        timestamp_note=timestamp_note,
        hard_fail=hard_fail,
        warn=warn,
    )
    (outdir / "readiness_report.txt").write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"\nArtifacts written to: {outdir.resolve()}")


if __name__ == "__main__":
    main()