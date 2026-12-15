# 可视化轮 VIS-1 计划

- 日期：2026-12-15
- 工作树：`/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26`（分支 `research/viscdf-paper-round36`）
- 输出目录：`/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_vis1`

## 规则
- 只做可视化，不改任何冻结构建。
- 这一轮不是数据采集，演示内容不产生任何论文指标。
- 磁盘 ≤ 92 GB；每阶段自行放行 ≤ 3 次。
- 脚本先提交再运行。

## V0 衰减核实
- 报告冻结的 `F3a'` 实际使用的 `temporal_decay_time`、FREE/OCCUPIED/UNKNOWN 判定阈值及配置文件路径。
- 统计第 39 轮 290 窗中因衰减从 FREE 或 OCCUPIED 退回 UNKNOWN 的格子数（预期 0）。

## V1 数据来源
- 优先使用第 39 轮计分窗原始记录（需足以逐帧回放完整地图）。
- 记录不够的窗，用冻结构建在同一场景重跑一次并全程记录，画面角标注明“演示重跑，不计分”，回报中说明与计分窗结果是否一致。

## V2 四个视频
1. 视频 1：难场景（`sc27`），`F3a'` 与 `F0L` 左右并排（`F3a'` 到达、`F0L` 未到）。
2. 视频 2：同一场景（`sc27`），`F3a'` 与 `Cand-AV-R` 左右并排（体现视点选择差异）。
3. 视频 3：易场景（`sc29`），`F3a'` 完整一窗。
4. 视频 4：场景 34，`F3a'` 发生接触的那一窗（`c642r39t1f3ap34021e1`），高亮格 `21430`，标注“标成 FREE 但箱子伸入 13.75 mm”。

## 输出格式
- MP4：1920×1080，30 fps，1× 与 2× 各一版。
- GIF：960×540，15 fps，每个 ≤ 20 MB。
- 关键帧截图：每个视频 3 张 PNG。
