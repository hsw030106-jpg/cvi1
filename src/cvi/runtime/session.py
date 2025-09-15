# src/cvi/runtime/session.py
from typing import Dict, List, Any
import numpy as np

from cvi.signals.features import compute_window_features
from cvi.objective.objective import compute_J, in_target_zone
from cvi.safety.safety import check_window
from cvi.data.io import append_rows
from cvi.data.types import Decision
from cvi.control.esc import ESCController

def _get_series(win, names):
    """
    从 win 中按别名列表依次查找首个存在的列，返回 numpy 数组；找不到返回 None。
    win 既可能是 pandas DataFrame，也可能是 dict-like 结构。
    """
    import numpy as np
    import pandas as pd

    # 把 win 兼容成 DataFrame 或 dict 读取
    if hasattr(win, "keys"):
        cols = set(win.keys())
    elif hasattr(win, "columns"):
        cols = set(list(win.columns))
    else:
        cols = set()

    pick = None
    for nm in names:
        if nm in cols:
            pick = nm
            break
    if pick is None:
        # 宽松一点：忽略大小写再匹配一次
        lowmap = {str(c).lower(): c for c in cols}
        for nm in names:
            if nm.lower() in lowmap:
                pick = lowmap[nm.lower()]
                break

    if pick is None:
        return None

    try:
        if hasattr(win, "loc") or hasattr(win, "iloc"):
            s = win[pick]
            return s.to_numpy() if hasattr(s, "to_numpy") else np.asarray(s)
        elif isinstance(win, dict):
            return np.asarray(win[pick])
    except Exception:
        return None
    return None


def _compute_z_from_signal(sig, baseline_sec, sample_rate, tail_sec):
    """
    用 (尾部均值 - 基线均值) / 基线std 来计算 z。
    - sig: 1D 数组
    - baseline_sec: 基线时长（秒）
    - sample_rate: 采样率（Hz），如未知则退化用长度切分
    - tail_sec: 尾部窗口（秒）
    """
    import numpy as np

    if sig is None:
        return np.nan

    n = len(sig)
    if n < 8:
        return np.nan

    # 如果没有可靠采样率，退化为按比例切分
    if sample_rate is None or sample_rate <= 0:
        # 基线取前 25%，尾部取后 25%
        b_end = max(1, int(0.25 * n))
        t_start = max(0, int(0.75 * n))
    else:
        b_end = max(1, int(baseline_sec * sample_rate))
        t_len = max(1, int(tail_sec * sample_rate))
        t_start = max(0, n - t_len)

    base = sig[:min(b_end, n)]
    tail = sig[t_start:n]

    mu_b = float(np.nanmean(base))
    sd_b = float(np.nanstd(base, ddof=1)) if len(base) > 1 else 0.0
    mu_t = float(np.nanmean(tail))

    if sd_b <= 1e-8:
        return np.nan
    return (mu_t - mu_b) / sd_b


def _backfill_z_features_if_needed(feats, win, cfg, sample_rate=None):
    """
    若 feats 中 z_flow/z_sto2 缺失或为 NaN，则尝试用原始通道回填。
    优先读取 YAML 的 signals 映射，其次使用常见别名（包含 ppg_pi）。
    """
    import math

    baseline_sec = int(cfg["objective"]["normalization"]["baseline_sec"])
    tail_sec = int(cfg["objective"]["steady_tail_sec"])

    # 1) 优先使用 YAML 的列名映射
    sigmap = cfg.get("signals", {}) or {}
    flow_col = (sigmap.get("flow") or "").strip() if isinstance(sigmap.get("flow"), str) else ""
    sto2_col = (sigmap.get("sto2") or "").strip() if isinstance(sigmap.get("sto2"), str) else ""

    # 采样率：YAML 优先，其次保持调用方传入
    if sample_rate is None:
        sr = sigmap.get("sample_rate_hz")
        if isinstance(sr, (int, float)) and sr > 0:
            sample_rate = float(sr)

    # 2) 常见别名（加入 ppg_pi 作为 flow 的代理；映射列名优先放在列表最前）
    flow_aliases = [nm for nm in [flow_col, "ppg_pi", "flow", "flow_rate", "q", "Q", "blood_flow"] if nm]
    sto2_aliases = [nm for nm in [sto2_col, "sto2", "StO2", "sTO2", "so2", "oxygen_sat", "oxy", "spO2"] if nm]

    # 3) 回填 z_flow
    zf = feats.get("z_flow")
    need_flow = (zf is None) or (isinstance(zf, float) and math.isnan(zf))
    if need_flow:
        sig = _get_series(win, flow_aliases)  # 你之前已有 _get_series
        zf_new = _compute_z_from_signal(sig, baseline_sec, sample_rate, tail_sec)  # 你之前已有该函数
        feats["z_flow"] = zf_new

    # 4) 回填 z_sto2
    zs = feats.get("z_sto2")
    need_sto2 = (zs is None) or (isinstance(zs, float) and math.isnan(zs))
    if need_sto2:
        sig = _get_series(win, sto2_aliases)
        zs_new = _compute_z_from_signal(sig, baseline_sec, sample_rate, tail_sec)
        feats["z_sto2"] = zs_new

    return feats

def _ensure_cfg_defaults(cfg: Dict[str, Any], round_duration: int) -> None:
    """
    给运行所需的关键配置写入默认值，避免 KeyError。
    原地修改 cfg。
    """
    # === bounds（控制变量边界）===
    b = cfg.setdefault("bounds", {})
    # 若你们控制的不是“频率”，仍保留键名 freq，数值按需改
    b.setdefault("freq", [0.10, 1.00])

    # === objective 根 ===
    obj = cfg.setdefault("objective", {})

    # weights（J 的性能项权重）
    w = obj.setdefault("weights", {})
    w.setdefault("z_flow", 1.0)
    w.setdefault("z_sto2", 1.0)

    # target_zone（硬判定阈值）
    tz = obj.setdefault("target_zone", {})
    tz.setdefault("z_flow", 0.5)
    tz.setdefault("z_sto2", 0.5)
    tz.setdefault("temp_max", 36.0)
    tz.setdefault("motion_max", 0.6)

    # penalties（J 的软惩罚）
    pen = obj.setdefault("penalties", {})
    pen.setdefault("lambda_temp", 1.0)
    pen.setdefault("lambda_motion", 1.0)

    # normalization（基线窗口；若缺省，取回合时长的 2 倍，但至少 60s）
    norm = obj.setdefault("normalization", {})
    norm.setdefault("baseline_sec", max(60, int(round_duration) * 2))

    # 每回合尾部用于稳态统计的窗口（秒）
    obj.setdefault("steady_tail_sec", 10)

    # 控制器可选参数（允许配置覆盖）
    ctrl = cfg.setdefault("control", {})
    ctrl.setdefault("duty", 0.5)
    ctrl.setdefault("pmax", 0.8)

    # === safety（安全阈值）===
    # check_window(feats, cfg) 里直接访问 cfg["safety"]，因此这里保证一定存在
    sfty = cfg.setdefault("safety", {})
    # 直接提供扁平键，最稳妥的兼容方式
    sfty.setdefault("temp_max", tz.get("temp_max", 36.0))
    sfty.setdefault("motion_max", tz.get("motion_max", 0.6))
    # 兼容一些可能的实现（若内部使用嵌套 thresholds，也一并提供）
    th = sfty.setdefault("thresholds", {})
    th.setdefault("temp_max", sfty["temp_max"])
    th.setdefault("motion_max", sfty["motion_max"])


class Session:
    """
    ESC 会话：
      suggest -> apply -> read_window -> 特征 -> 安全/目标 -> observe -> 记录
    """

    def __init__(
        self,
        device,
        preset: Dict,
        round_duration: int = 40,
        rounds: int = 12,
        log_path: str = "data/reports/esc_run.csv",
    ):
        # 复制一份配置，避免外部引用被修改
        self.cfg: Dict[str, Any] = dict(preset) if isinstance(preset, dict) else preset
        self.device = device
        self.round_duration = int(round_duration)
        self.rounds = int(rounds)
        self.log_path = log_path

        # 关键：给配置打默认值兜底（避免 KeyError）
        _ensure_cfg_defaults(self.cfg, self.round_duration)

        # 初始化控制器（允许从 cfg.control 覆盖 duty/pmax）
        freq_bounds = tuple(self.cfg["bounds"]["freq"])
        duty = float(self.cfg.get("control", {}).get("duty", 0.5))
        pmax = float(self.cfg.get("control", {}).get("pmax", 0.8))
        self.ctrl = ESCController(bounds=freq_bounds, duty=duty, pmax=pmax)

    def run(self):
        logs: List[dict] = []

        base = int(self.cfg["objective"]["normalization"]["baseline_sec"])
        tail = int(self.cfg["objective"]["steady_tail_sec"])

        for r in range(1, self.rounds + 1):
            # 1) 控制器给出当前回合的控制决策
            dec: Decision = self.ctrl.suggest()

            # 2) 将决策作用到设备（模拟/回放）
            self.device.apply(dec)

            # 3) 读取一个“回合窗口”的数据
            win = self.device.read_window(self.round_duration)

            # 4) 计算窗口特征
            feats = compute_window_features(win, baseline_sec=base, steady_tail_sec=tail)
            # 若 z_flow / z_sto2 缺失或 NaN，尝试从原始通道回填
            # 若你的设备能提供 sample_rate，可传入；这里先用 None
            feats = _backfill_z_features_if_needed(feats, win, self.cfg, sample_rate=None)
            # 5) 安全检查 & 目标函数 & 目标区判定
            safe_info = check_window(feats, self.cfg)          # 期望返回 {'safe': bool, 'reason': str}
            J = compute_J(feats, self.cfg)                     # 目标函数
            in_zone = in_target_zone(feats, self.cfg)          # 是否在目标区

            # 6) 将奖励与安全信号反馈给控制器
            self.ctrl.observe(reward=J, safe=safe_info["safe"])

            # 7) 记录日志（把 NaN 变成 None，便于 CSV/JSON 兼容）
            row = {
                "round": r,
                "J": J,
                "in_target": in_zone,
                "safe": safe_info["safe"],
                "reason": safe_info.get("reason"),
                "freq": getattr(dec, "freq", None),
                "duty": getattr(dec, "duty", None),
                "pmax": getattr(dec, "pmax", None),
                **{
                    k: (None if isinstance(v, float) and np.isnan(v) else v)
                    for k, v in feats.items()
                },
            }
            logs.append(row)

        # 8) 追加写入日志
        append_rows(logs, self.log_path)
        return logs