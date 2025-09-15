# experiments/replay/ingest_physionet.py
# 用法（PowerShell）：
#   python experiments/replay/ingest_physionet.py --record D:/physionetdatabase/s10_run --out data/interim/s10_run.parquet
# 依赖：
#   pip install wfdb pandas pyarrow numpy

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import wfdb

def _pick(names, patterns):
    """在通道名列表中按模式优先匹配一个通道名；返回第一个命中的名字或 None"""
    for pat in patterns:
        r = re.compile(pat, re.I)
        for n in names:
            if r.search(n):
                return n
    return None

def _second_bins(n, fs):
    """返回每个样本所属的秒级索引（0,1,2,...）"""
    idx = (np.arange(n) / fs).astype(int)
    return idx

def _agg_to_1hz(df, fs, names):
    """
    将高采样率样本聚合到 1Hz：
      ppg_pi: 每秒 (max-min)
      imu_motion: 若有 ACC 通道 → sqrt(x^2+y^2+z^2) 的每秒 RMS；若只有一个 ACC → 该列 RMS
      skin_temp/ipg: 每秒均值
    """
    N = len(df)
    sec = _second_bins(N, fs)
    df = df.copy()
    df["sec"] = sec

    out = pd.DataFrame({"timestamp": np.unique(sec)})

    # ----- PPG_PI -----
    ppg_col = names.get("ppg")
    if ppg_col is not None:
        g = df.groupby("sec")[ppg_col]
        ppg_pi = (g.max() - g.min()).rename("ppg_pi")
        out = out.merge(ppg_pi, left_on="timestamp", right_index=True, how="left")
    else:
        out["ppg_pi"] = np.nan

    # ----- IPG -----
    ipg_col = names.get("ipg")
    if ipg_col is not None:
        ipg_mean = df.groupby("sec")[ipg_col].mean().rename("ipg")
        out = out.merge(ipg_mean, left_on="timestamp", right_index=True, how="left")
    else:
        out["ipg"] = np.nan

    # ----- 温度 -----
    temp_col = names.get("temp")
    if temp_col is not None:
        temp_mean = df.groupby("sec")[temp_col].mean().rename("skin_temp")
        out = out.merge(temp_mean, left_on="timestamp", right_index=True, how="left")
    else:
        out["skin_temp"] = np.nan

    # ----- 体动（ACC） -----
    accx, accy, accz = names.get("accx"), names.get("accy"), names.get("accz")
    acc_single = names.get("acc")
    if accx and accy and accz:
        v = np.sqrt(df[accx]**2 + df[accy]**2 + df[accz]**2)
        df["_accmag"] = v
        mot = df.groupby("sec")["_accmag"].apply(lambda s: float(np.sqrt(np.nanmean(s**2)))).rename("imu_motion")
        out = out.merge(mot, left_on="timestamp", right_index=True, how="left")
        df.drop(columns=["_accmag"], inplace=True)
    elif acc_single:
        mot = df.groupby("sec")[acc_single].apply(lambda s: float(np.sqrt(np.nanmean(s**2)))).rename("imu_motion")
        out = out.merge(mot, left_on="timestamp", right_index=True, how="left")
    else:
        out["imu_motion"] = np.nan

    # ----- sto2 （多数公开集没有）-----
    out["sto2"] = np.nan

    return out

def ingest(record_path: str, output_path: str):
    # 读 WFDB
    rec = wfdb.rdrecord(record_path)
    sig = rec.p_signal.astype(float)  # (N, C)
    names = rec.sig_name
    fs = float(rec.fs)

    df = pd.DataFrame(sig, columns=names)

    # 映射通道名（尽量自动匹配）
    # 你也可以在这里手动固定，比如 ppg_name = "Pleth"
    ppg_name = _pick(names, [r"PPG", r"PLETH", r"IR", r"RED", r"pulse", r"photopleth"])
    ipg_name = _pick(names, [r"IPG", r"impedance"])
    temp_name = _pick(names, [r"Temp", r"Skin", r"Therm", r"TEMP"])
    accx_name = _pick(names, [r"ACC[_\- ]?X", r"AX", r"ACCX"])
    accy_name = _pick(names, [r"ACC[_\- ]?Y", r"AY", r"ACCY"])
    accz_name = _pick(names, [r"ACC[_\- ]?Z", r"AZ", r"ACCZ"])
    acc_single_name = None
    if not (accx_name and accy_name and accz_name):
        acc_single_name = _pick(names, [r"ACC", r"Accel", r"IMU"])

    name_map = {
        "ppg": ppg_name,
        "ipg": ipg_name,
        "temp": temp_name,
        "accx": accx_name,
        "accy": accy_name,
        "accz": accz_name,
        "acc": acc_single_name,
    }

    samples_1hz = _agg_to_1hz(df, fs, name_map)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    samples_1hz.to_parquet(output_path, index=False)
    print(f"[OK] fs={fs}, columns={list(samples_1hz.columns)}")
    print(f"[Saved] {output_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, help="WFDB 记录路径（不带扩展名），例如 D:/physionetdatabase/s10_run")
    ap.add_argument("--out", required=True, help="输出 parquet 路径，例如 data/interim/s10_run.parquet")
    args = ap.parse_args()
    ingest(args.record, args.out)