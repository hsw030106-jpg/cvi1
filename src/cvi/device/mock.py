# src/cvi/device/mock.py
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
from cvi.data.types import Decision


class MockDevice:
    """
    从 parquet 回放样本，面向 ESC/诊断使用的“分析友好型” Mock 设备。

    约定：
    - 优先从 'timestamp' 推断采样率（单位 Hz）；若没有则默认 1 Hz
    - read_window(seconds) 按采样率取整段窗口
    - 永不返回空窗口：若到达末尾，则返回最后一行的“夹住窗口”
    - 返回类型：Pandas DataFrame，包含至少以下列（缺少的会在 __init__ 时补 NaN）
        ['timestamp', 'ppg_pi', 'ipg', 'skin_temp', 'imu_motion', 'sto2', 'temp', 'motion']
      其中 temp=skin_temp，motion=imu_motion（便于上层直接使用）
    - 对外暴露：
        self.df               : 完整原始 DataFrame
        self.sample_rate_hz   : 采样率（float）
        self.ptr              : 下一次读取的起始行索引（int）
        self.params           : 最近一次 apply 的控制参数（Decision）
    """

    REQUIRED_COLS = ["ppg_pi", "ipg", "skin_temp", "imu_motion", "sto2"]

    def __init__(self, parquet_path: str):
        df = pd.read_parquet(parquet_path)

        # 标准化列：补齐缺列为 NaN
        for col in self.REQUIRED_COLS:
            if col not in df.columns:
                df[col] = np.nan

        # 标准化时间列：有则保留；无则用 RangeIndex 当时间
        if "timestamp" not in df.columns:
            df["timestamp"] = np.arange(len(df), dtype=np.int64)

        # 尝试推断采样率：根据连续的 timestamp 差分（秒）
        self.sample_rate_hz = self._infer_sample_rate(df)

        # 统一数值类型（能转的都转 float）
        for col in ["ppg_pi", "ipg", "skin_temp", "imu_motion", "sto2"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

        # 备份完整数据与游标
        self.df = df.reset_index(drop=True)
        self.ptr = 0
        self.params: Optional[Decision] = None

    # ---------- 公共接口 ----------

    def apply(self, params: Decision):
        """回放模式不真正作用，但保留最近一次控制参数，便于记录/调试。"""
        self.params = params

    def health(self) -> Dict[str, Any]:
        """返回设备健康状态与指针信息。"""
        return {"ok": True, "ptr": int(self.ptr), "len": int(len(self.df))}

    def read_window(self, seconds: int) -> pd.DataFrame:
        """
        读取一个长度约等于 seconds 的窗口（以采样率换算为样本数）。
        - 若剩余样本不足则夹住到末尾，保证窗口非空
        - 返回 DataFrame，列包含：
            ['timestamp','ppg_pi','ipg','skin_temp','imu_motion','sto2','temp','motion']
        """
        n = max(1, int(round(seconds * float(self.sample_rate_hz or 1.0))))

        start = int(self.ptr)
        end = min(start + n, len(self.df))

        if start >= len(self.df):
            # 已到末尾：返回最后一行
            chunk = self.df.iloc[[-1]].copy()
        else:
            chunk = self.df.iloc[start:end].copy()

        # 前移指针
        self.ptr = end

        # 保证列齐全 + 提供 temp/motion 便利别名
        out = chunk[["timestamp", "ppg_pi", "ipg", "skin_temp", "imu_motion", "sto2"]].copy()
        out["temp"] = out["skin_temp"]
        out["motion"] = out["imu_motion"]

        return out.reset_index(drop=True)

    # ---------- 实用小工具 ----------

    def reset(self):
        """重置游标到起点。"""
        self.ptr = 0

    def remaining(self) -> int:
        """返回剩余可读样本数。"""
        return max(0, len(self.df) - int(self.ptr))

    # ---------- 内部方法 ----------

    @staticmethod
    def _infer_sample_rate(df: pd.DataFrame) -> float:
        """
        根据 timestamp 推断采样率（Hz）。
        - 若 timestamp 单位是秒且等间隔：采样率≈ 1 / median(diff)
        - 若无法推断/异常：返回 1.0
        """
        try:
            ts = pd.to_numeric(df["timestamp"], errors="coerce").astype(float)
            d = np.diff(ts.values)
            d = d[np.isfinite(d) & (d > 0)]
            if d.size == 0:
                return 1.0
            median_step = float(np.median(d))
            if median_step <= 0:
                return 1.0
            sr = 1.0 / median_step
            # 合理范围兜底
            if not np.isfinite(sr) or sr <= 0:
                return 1.0
            return float(sr)
        except Exception:
            return 1.0