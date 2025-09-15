
# analyze_parquet.py
# Usage (PowerShell):
#   python analyze_parquet.py --parquet data\interim\s10_run.parquet --out data\reports\parquet_report
#
# This script:
#   1) Loads a Parquet file with columns like: timestamp, ppg_pi, ipg, skin_temp, imu_motion, sto2
#   2) Prints dataset info and basic stats
#   3) Writes two CSVs: summary_stats.csv, missing_values.csv
#   4) Saves line charts for key signals (one PNG per signal)
#
# Dependencies:
#   pip install pandas numpy pyarrow matplotlib

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import textwrap

KEY_COLS = ["ppg_pi", "ipg", "skin_temp", "imu_motion", "sto2"]

def nice_print(title: str, body: str):
    print("\n" + "="*len(title))
    print(title)
    print("="*len(title))
    print(textwrap.dedent(body))

def ensure_monotonic_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" not in df.columns:
        # Create a synthetic timestamp (seconds) if absent
        df = df.copy()
        df["timestamp"] = np.arange(len(df), dtype=int)
        return df

    # Try cast to numeric if it's not already numeric
    ts = pd.to_numeric(df["timestamp"], errors="coerce")
    if ts.isna().all():
        # fallback: ordinal index
        df = df.copy()
        df["timestamp"] = np.arange(len(df), dtype=int)
        return df

    # If timestamp looks like datetime strings, convert to seconds from start
    if not np.issubdtype(ts.dtype, np.number):
        ts2 = pd.to_datetime(df["timestamp"], errors="coerce")
        if ts2.notna().any():
            # convert to epoch seconds relative to first valid
            base = ts2.dropna().iloc[0]
            secs = (ts2 - base).dt.total_seconds()
            df = df.copy()
            df["timestamp"] = secs.fillna(method="ffill").fillna(method="bfill").astype(float)
            return df

    df = df.copy()
    df["timestamp"] = ts.fillna(method="ffill").fillna(method="bfill")
    return df

def plot_signal(df: pd.DataFrame, col: str, outdir: Path):
    if col not in df.columns:
        return
    s = pd.to_numeric(df[col], errors="coerce")
    if s.notna().sum() < 2:
        return
    fig = plt.figure(figsize=(9, 3.5))
    plt.plot(df["timestamp"], s)
    plt.xlabel("time (s)")
    plt.ylabel(col)
    plt.title(f"{col} over time")
    fig.tight_layout()
    fig.savefig(outdir / f"{col}.png", dpi=160)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description="Analyze CVI parquet samples")
    ap.add_argument("--parquet", required=True, help="Path to input parquet file")
    ap.add_argument("--out", required=True, help="Directory to write reports")
    args = ap.parse_args()

    in_path = Path(args.parquet)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(in_path)
    df = ensure_monotonic_timestamp(df)

    # Standardize key columns presence
    for c in KEY_COLS:
        if c not in df.columns:
            df[c] = np.nan

    # Print basic info
    nice_print("Dataset shape", f"{df.shape[0]} rows x {df.shape[1]} cols")
    nice_print("Columns", ", ".join(map(str, df.columns.tolist())))

    # Head / dtypes
    print("\nFirst 5 rows:")
    print(df.head(5).to_string(index=False))

    print("\nDTypes:")
    print(df.dtypes.to_string())

    # Summary stats
    stats = df[["timestamp"] + KEY_COLS].apply(pd.to_numeric, errors="coerce").describe().T
    stats.to_csv(outdir / "summary_stats.csv")
    nice_print("Saved", str(outdir / "summary_stats.csv"))

    # Missing values report
    missing = df[["timestamp"] + KEY_COLS].isna().sum().rename("missing_count").to_frame()
    missing["missing_ratio"] = (missing["missing_count"] / len(df)).round(4)
    missing.to_csv(outdir / "missing_values.csv")
    nice_print("Saved", str(outdir / "missing_values.csv"))

    # Simple rolling averages (optional, 30-second window if long enough)
    if len(df) >= 60:
        roll = df[["timestamp"] + KEY_COLS].apply(pd.to_numeric, errors="coerce").copy()
        for c in KEY_COLS:
            if c in roll:
                roll[f"{c}_roll30"] = roll[c].rolling(30, min_periods=5).mean()
        roll.to_csv(outdir / "rolling_averages.csv", index=False)
        nice_print("Saved", str(outdir / "rolling_averages.csv"))

    # Plots for key signals
    for c in KEY_COLS:
        plot_signal(df, c, outdir)

    print("\nDone.")
    print(f"Artifacts written to: {outdir.resolve()}")

if __name__ == "__main__":
    main()
