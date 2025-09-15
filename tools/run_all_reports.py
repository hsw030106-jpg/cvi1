#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
一键跑全套并生成 Markdown 报告

会做的事（按顺序）：
1) 跑 plot_success_rate.py（stable / showcase 各一次，带 CSV 导出）
2) 跑 plot_metrics.py（stable / showcase 各一次，导出 J 曲线 / z_flow 与门槛 / 滑动达标率 + CSV）
3) 跑 compare_configs.py（累计达标率双配置对比图）
4) 跑 hist_zflow.py（showcase，直方图）
5) 跑 grid_sweep_threshold.py（showcase，扫描阈值 → CSV + 热力图）
6) （可选）跑 debug_windows.py（统计唯一窗口）、scan_parquet_rolling.py（滑窗大样本）

并汇总所有结果，生成一份 report.md。

用法：
  python tools/run_all_reports.py ^
    --config-stable configs/stable.yaml ^
    --config-showcase configs/showcase.yaml ^
    --parquet data/interim/s10_run_fixed.parquet ^
    --rounds 30 ^
    --round-duration 40 ^
    --outdir outputs/report ^
    --moving-k 5 ^
    --include-debug
"""
import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path

def _posix(p: Path) -> str:
    return p.as_posix()

def _run(cmd, cwd=None):
    print("[RUN]", " ".join(str(x) for x in cmd))
    completed = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if completed.returncode != 0:
        print("STDOUT:\n", completed.stdout)
        print("STDERR:\n", completed.stderr)
        raise RuntimeError(f"Command failed: {' '.join(str(x) for x in cmd)}")
    if completed.stdout:
        print(completed.stdout.strip())
    if completed.stderr:
        print(completed.stderr.strip())
    return completed

def _read_csv_last_rate(csv_path: Path):
    """从 detail_xxx.csv 读取最终累计达标率（最后一行的 cum_rate）。"""
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        if "cum_rate" in df.columns:
            return float(df["cum_rate"].iloc[-1]), int(df["in_target"].sum()), int(df.shape[0])
        if "in_target" in df.columns and "round" in df.columns:
            cum = df["in_target"].cumsum().values / (df["round"].values)
            return float(cum[-1]), int(df["in_target"].sum()), int(df.shape[0])
    except Exception as e:
        print(f"[WARN] 读取 {csv_path} 失败：{e}")
    return None, None, None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-stable", required=True)
    parser.add_argument("--config-showcase", required=True)
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--round-duration", type=int, default=40)
    parser.add_argument("--outdir", default="outputs/report")
    parser.add_argument("--moving-k", type=int, default=5)
    parser.add_argument("--thr-start", type=float, default=0.05)
    parser.add_argument("--thr-stop", type=float, default=0.60)
    parser.add_argument("--thr-step", type=float, default=0.05)
    parser.add_argument("--sample-rate-hz", type=float, default=1.0)
    parser.add_argument("--window-sec", type=int, default=40)  # for rolling scan
    parser.add_argument("--step-sec", type=int, default=10)    # for rolling scan
    parser.add_argument("--baseline-sec", type=int, default=40)
    parser.add_argument("--tail-sec", type=int, default=10)
    parser.add_argument("--include-debug", action="store_true", help="可选：同时跑 debug_windows 与 scan_parquet_rolling")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    # 子目录
    plots_stable = outdir / "plots_stable"
    plots_show = outdir / "plots_showcase"
    compare_dir = outdir / "compare"
    hist_dir = outdir / "hist"
    sweep_dir = outdir / "sweep"
    rolling_dir = outdir / "rolling_scan"
    debug_dir = outdir / "debug"

    for d in [plots_stable, plots_show, compare_dir, hist_dir, sweep_dir]:
        d.mkdir(parents=True, exist_ok=True)
    if args.include_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
        rolling_dir.mkdir(parents=True, exist_ok=True)

    # 1) 累计达标率图（stable / showcase）+ 导出 csv
    psr = base_dir / "plot_success_rate.py"
    detail_stable = outdir / "detail_stable.csv"
    detail_show = outdir / "detail_showcase.csv"
    sr_stable_png = plots_stable / "success_rate.png"
    sr_show_png = plots_show / "success_rate.png"

    _run([sys.executable, str(psr),
          "--config", args.config_stable,
          "--parquet", args.parquet,
          "--rounds", str(args.rounds),
          "--round-duration", str(args.round_duration),
          "--out", str(sr_stable_png),
          "--dump-csv", str(detail_stable)])

    _run([sys.executable, str(psr),
          "--config", args.config_showcase,
          "--parquet", args.parquet,
          "--rounds", str(args.rounds),
          "--round-duration", str(args.round_duration),
          "--out", str(sr_show_png),
          "--dump-csv", str(detail_show)])

    # 2) 多图（J / z_flow / 滑动达标率）+ csv
    pmetrics = base_dir / "plot_metrics.py"
    _run([sys.executable, str(pmetrics),
          "--config", args.config_stable,
          "--parquet", args.parquet,
          "--rounds", str(args.rounds),
          "--round-duration", str(args.round_duration),
          "--outdir", str(plots_stable),
          "--dump-csv", str(detail_stable),
          "--moving-k", str(args.moving_k)])

    _run([sys.executable, str(pmetrics),
          "--config", args.config_showcase,
          "--parquet", args.parquet,
          "--rounds", str(args.rounds),
          "--round-duration", str(args.round_duration),
          "--outdir", str(plots_show),
          "--dump-csv", str(detail_show),
          "--moving-k", str(args.moving_k)])

    # 3) 双配置对比图
    pcompare = base_dir / "compare_configs.py"
    compare_png = compare_dir / "compare_stable_vs_showcase.png"
    _run([sys.executable, str(pcompare),
          "--config-a", args.config_stable,
          "--config-b", args.config_showcase,
          "--parquet", args.parquet,
          "--rounds", str(args.rounds),
          "--round-duration", str(args.round_duration),
          "--out", str(compare_png)])

    # 4) 直方图（showcase）
    phist = base_dir / "hist_zflow.py"
    zhist_png = hist_dir / "zflow_hist_showcase.png"
    _run([sys.executable, str(phist),
          "--config", args.config_showcase,
          "--parquet", args.parquet,
          "--rounds", "200",
          "--round-duration", str(args.round_duration),
          "--out", str(zhist_png)])

    # 5) 阈值扫描（showcase）
    psweep = base_dir / "grid_sweep_threshold.py"
    sweep_csv = sweep_dir / "sweep_threshold.csv"
    sweep_png = sweep_dir / "sweep_threshold_heatmap.png"
    _run([sys.executable, str(psweep),
          "--config", args.config_showcase,
          "--parquet", args.parquet,
          "--rounds", "60",
          "--round-duration", str(args.round_duration),
          "--thr-start", str(args.thr_start),
          "--thr-stop", str(args.thr_stop),
          "--thr-step", str(args.thr_step),
          "--out-csv", str(sweep_csv),
          "--out-heatmap", str(sweep_png)])

    # 6) 可选：窗口覆盖/滑窗扫描
    debug_csv = None
    rolling_csv = None
    rolling_hist_png = None
    rolling_line_png = None
    if args.include_debug:
        pdebug = base_dir / "debug_windows.py"
        debug_csv = debug_dir / "debug_windows.csv"
        _run([sys.executable, str(pdebug),
              "--config", args.config_showcase,
              "--parquet", args.parquet,
              "--rounds", "200",
              "--round-duration", str(args.round_duration),
              "--out-csv", str(debug_csv)])

        proll = base_dir / "scan_parquet_rolling.py"
        rolling_csv = rolling_dir / "rolling_windows.csv"
        rolling_hist_png = rolling_dir / "zflow_hist_large.png"
        rolling_line_png = rolling_dir / "success_rate_vs_threshold.png"
        _run([sys.executable, str(proll),
              "--parquet", args.parquet,
              "--window-sec", str(args.window_sec),
              "--step-sec", str(args.step_sec),
              "--baseline-sec", str(args.baseline_sec),
              "--tail-sec", str(args.tail_sec),
              "--sample-rate-hz", str(args.sample_rate_hz),
              "--outdir", str(rolling_dir)])

    # ========= 汇总 & 生成 report.md =========
    stable_rate, stable_hits, stable_n = _read_csv_last_rate(detail_stable)
    show_rate, show_hits, show_n = _read_csv_last_rate(detail_show)

    # 读取 sweep CSV
    sweep_rows = []
    th_best = None
    try:
        import pandas as pd
        s = pd.read_csv(sweep_csv)
        s = s.sort_values("z_flow_threshold")
        sweep_rows = s.to_dict("records")
        if not s.empty:
            idx = s["success_rate"].idxmax()
            th_best = (float(s.loc[idx, "z_flow_threshold"]),
                       float(s.loc[idx, "success_rate"]))
    except Exception as e:
        print(f"[WARN] 读取 sweep CSV 失败：{e}")

    # 读取 debug/rolling 结果（可选）
    debug_uniques = None
    if debug_csv is not None and Path(debug_csv).exists():
        try:
            import pandas as pd
            d = pd.read_csv(debug_csv)
            debug_uniques = d[["start_ts", "end_ts"]].drop_duplicates().shape[0]
        except Exception as e:
            print(f"[WARN] 读取 debug_windows.csv 失败：{e}")

    rolling_n = None
    if rolling_csv is not None and Path(rolling_csv).exists():
        try:
            import pandas as pd
            r = pd.read_csv(rolling_csv)
            rolling_n = int(r.shape[0])
        except Exception as e:
            print(f"[WARN] 读取 rolling_windows.csv 失败：{e}")

    # 生成 Markdown
    report_md = outdir / "report.md"
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = []
    lines.append(f"# 实验报告（自动生成）  \n*生成时间：{ts}*")
    lines.append("")
    lines.append("## 0. 基本信息")
    lines.append(f"- 数据：`{_posix(Path(args.parquet))}`")
    lines.append(f"- 轮数：{args.rounds}；回合时长：{args.round_duration}s；moving-k：{args.moving_k}")
    lines.append("")

    lines.append("## 1. 单配置累计达标率")
    if stable_rate is not None:
        lines.append(f"- **stable**：达标回合 **{stable_hits}/{stable_n}**（累计达标率 **{stable_rate:.0%}**）  ")
    if show_rate is not None:
        lines.append(f"- **showcase**：达标回合 **{show_hits}/{show_n}**（累计达标率 **{show_rate:.0%}**）  ")
    lines.append("")
    lines.append("### 1.1 成果图（stable）")
    lines.append(f"![success_rate_stable]({_posix(sr_stable_png)})")
    lines.append("")
    lines.append("### 1.2 成果图（showcase）")
    lines.append(f"![success_rate_showcase]({_posix(sr_show_png)})")
    lines.append("")

    lines.append("## 2. 多指标可视化")
    lines.append("### 2.1 stable：J 曲线 / z_flow 与门槛 / 滑动达标率")
    lines.append(f"![J_curve_stable]({_posix(plots_stable/'J_curve.png')})")
    lines.append(f"![zflow_thr_stable]({_posix(plots_stable/'zflow_with_threshold.png')})")
    lines.append(f"![moving_rate_stable]({_posix(plots_stable/f'moving_success_rate_k{args.moving_k}.png')})")
    lines.append("")
    lines.append("### 2.2 showcase：J 曲线 / z_flow 与门槛 / 滑动达标率")
    lines.append(f"![J_curve_show]({_posix(plots_show/'J_curve.png')})")
    lines.append(f"![zflow_thr_show]({_posix(plots_show/'zflow_with_threshold.png')})")
    lines.append(f"![moving_rate_show]({_posix(plots_show/f'moving_success_rate_k{args.moving_k}.png')})")
    lines.append("")

    lines.append("## 3. 双配置对比（累计达标率）")
    lines.append(f"![compare]({_posix(compare_png)})")
    lines.append("")

    lines.append("## 4. z_flow 分布（showcase）")
    lines.append(f"![zflow_hist]({_posix(zhist_png)})")
    lines.append("")

    lines.append("## 5. 阈值扫描（showcase）")
    if th_best is not None:
        lines.append(f"- 最优门槛约为 **{th_best[0]:.2f}**，对应成功率 **{th_best[1]:.0%}**  ")
    lines.append(f"![sweep_heatmap]({_posix(sweep_png)})")
    if sweep_rows:
        lines.append("")
        lines.append("**阈值-成功率（部分）**")
        lines.append("")
        lines.append("| z_flow 阈值 | 成功率 |")
        lines.append("|---:|---:|")
        # 只展示前 8 个点，避免表太长
        for row in sweep_rows[:8]:
            lines.append(f"| {row['z_flow_threshold']:.2f} | {row['success_rate']:.2%} |")
    lines.append("")

    if args.include_debug:
        lines.append("## 6. 窗口覆盖 / 滑窗扫描（可选）")
        if debug_uniques is not None:
            lines.append(f"- 唯一窗口段数量（MockDevice）：**{debug_uniques}**")
        if rolling_n is not None:
            lines.append(f"- 滑窗样本数：**{rolling_n}**  ")
        if rolling_hist_png and Path(rolling_hist_png).exists():
            lines.append(f"![rolling_hist]({_posix(rolling_hist_png)})")
        if rolling_line_png and Path(rolling_line_png).exists():
            lines.append(f"![rolling_line]({_posix(rolling_line_png)})")
        if debug_csv and Path(debug_csv).exists():
            lines.append(f"- Debug CSV：`{_posix(Path(debug_csv))}`")
        if rolling_csv and Path(rolling_csv).exists():
            lines.append(f"- Rolling CSV：`{_posix(Path(rolling_csv))}`")
        lines.append("")

    # 结论
    lines.append("## 7. 结论与下一步")
    lines.append("- 两个配置（stable / showcase）在 30 回合条件下，累计达标率分别约为上述统计；随回合增多，累计率被后续不达标样本“摊薄”而下降，这是累计指标的正常行为。")
    lines.append("- z_flow 分布与阈值扫描显示：当前数据下超过门槛的样本占比不高，建议：")
    lines.append("  1) 展示场景：适当降低门槛（如 0.10–0.15），并温和化惩罚；")
    lines.append("  2) 稳健场景：在计算 z 之前做轻度平滑，或调整 baseline/tail 与窗口更匹配；")
    lines.append("  3) 数据层：换用含有效 sto2 的数据，开启 z_sto2 权重，提升可达性与鲁棒性。")
    lines.append("")

    report_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] 报告已生成：{_posix(report_md)}")

if __name__ == "__main__":
    main()