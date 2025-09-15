# 实验报告（自动生成）  
*生成时间：2025-09-07 14:11*

## 0. 基本信息
- 数据：`data/interim/s10_run_fixed.parquet`
- 轮数：30；回合时长：40s；moving-k：5

## 1. 单配置累计达标率
- **stable**：达标回合 **5/30**（累计达标率 **17%**）  
- **showcase**：达标回合 **6/30**（累计达标率 **20%**）  

### 1.1 成果图（stable）
![success_rate_stable](D:/cvi-closedloop1/outputs/report/plots_stable/success_rate.png)

### 1.2 成果图（showcase）
![success_rate_showcase](D:/cvi-closedloop1/outputs/report/plots_showcase/success_rate.png)

## 2. 多指标可视化
### 2.1 stable：J 曲线 / z_flow 与门槛 / 滑动达标率
![J_curve_stable](D:/cvi-closedloop1/outputs/report/plots_stable/J_curve.png)
![zflow_thr_stable](D:/cvi-closedloop1/outputs/report/plots_stable/zflow_with_threshold.png)
![moving_rate_stable](D:/cvi-closedloop1/outputs/report/plots_stable/moving_success_rate_k5.png)

### 2.2 showcase：J 曲线 / z_flow 与门槛 / 滑动达标率
![J_curve_show](D:/cvi-closedloop1/outputs/report/plots_showcase/J_curve.png)
![zflow_thr_show](D:/cvi-closedloop1/outputs/report/plots_showcase/zflow_with_threshold.png)
![moving_rate_show](D:/cvi-closedloop1/outputs/report/plots_showcase/moving_success_rate_k5.png)

## 3. 双配置对比（累计达标率）
![compare](D:/cvi-closedloop1/outputs/report/compare/compare_stable_vs_showcase.png)

## 4. z_flow 分布（showcase）
![zflow_hist](D:/cvi-closedloop1/outputs/report/hist/zflow_hist_showcase.png)

## 5. 阈值扫描（showcase）
- 最优门槛约为 **0.05**，对应成功率 **12%**  
![sweep_heatmap](D:/cvi-closedloop1/outputs/report/sweep/sweep_threshold_heatmap.png)

**阈值-成功率（部分）**

| z_flow 阈值 | 成功率 |
|---:|---:|
| 0.05 | 11.67% |
| 0.10 | 11.67% |
| 0.15 | 10.00% |
| 0.20 | 10.00% |
| 0.25 | 8.33% |
| 0.30 | 6.67% |
| 0.35 | 6.67% |
| 0.40 | 5.00% |

## 7. 结论与下一步
- 两个配置（stable / showcase）在 30 回合条件下，累计达标率分别约为上述统计；随回合增多，累计率被后续不达标样本“摊薄”而下降，这是累计指标的正常行为。
- z_flow 分布与阈值扫描显示：当前数据下超过门槛的样本占比不高，建议：
  1) 展示场景：适当降低门槛（如 0.10–0.15），并温和化惩罚；
  2) 稳健场景：在计算 z 之前做轻度平滑，或调整 baseline/tail 与窗口更匹配；
  3) 数据层：换用含有效 sto2 的数据，开启 z_sto2 权重，提升可达性与鲁棒性。
