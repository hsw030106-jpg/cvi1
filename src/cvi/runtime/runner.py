# src/cvi/runtime/runner.py
import argparse
import json
from pathlib import Path

from cvi.runtime.session import Session
from cvi.device.simulator import SimpleSimulator

try:
    from cvi.device.mock import MockDevice  # 回放设备：从 parquet 读取窗口数据
except Exception:
    MockDevice = None

# 可选引入 PyYAML（支持 .yaml/.yml）
try:
    import yaml
except ImportError:
    yaml = None


def main():
    ap = argparse.ArgumentParser(description="CVI Day1 runner: simulator or replay (mock).")
    ap.add_argument("--config", default="src/cvi/config/presets/1.json", help="配置文件路径（JSON/YAML）")
    ap.add_argument("--rounds", type=int, default=12, help="回合数")
    ap.add_argument("--round-duration", type=int, default=40, help="每回合窗口秒数")
    ap.add_argument("--log-path", default="data/reports/esc_run.csv", help="输出日志路径（CSV）")

    # 设备选择相关参数
    ap.add_argument("--device", choices=["sim", "mock"], default="sim", help="选择设备：sim=内置模拟器；mock=parquet回放")
    ap.add_argument("--parquet", default="", help="当 device=mock 时，指定输入 parquet 文件路径")

    args = ap.parse_args()

    # 读取配置（支持 .json / .yaml / .yml）
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"未找到配置文件：{cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        suffix = cfg_path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            if yaml is None:
                raise RuntimeError("检测到 YAML 配置，但未安装 pyyaml。请先运行: pip install pyyaml")
            preset = yaml.safe_load(f)
        else:
            preset = json.load(f)

    # 设备选择
    if args.device == "sim":
        device = SimpleSimulator()
    else:
        if MockDevice is None:
            raise RuntimeError("找不到 MockDevice。请先创建 src/cvi/device/mock.py 并实现 MockDevice 类。")
        if not args.parquet:
            raise ValueError("device=mock 时必须通过 --parquet 指定输入 parquet 文件。")
        if not Path(args.parquet).exists():
            raise FileNotFoundError(f"未找到 parquet 文件：{args.parquet}")
        device = MockDevice(args.parquet)

    # 运行会话
    sess = Session(
        device=device,
        preset=preset,
        round_duration=args.round_duration,
        rounds=args.rounds,
        log_path=args.log_path,
    )
    sess.run()

    print(f"Done. Logs at {args.log_path}")


if __name__ == "__main__":
    main()