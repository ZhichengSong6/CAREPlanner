# WAIT-1：REPAIR 等待归因计划（只做离线分析，揭盲后探索性）

- 日期：2026-12-15
- 工作树：`/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26`（分支 `research/viscdf-paper-round36`）
- 输出目录：`/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_wait1`

## 硬规则
- 只读：冻结构建 `F3a'` (`22cdd037…`)、`F0L` (`34d54e81…`)、tag `paper1-test-final`、第 39 轮记录。
- 不改代码和参数，不跑测试场景仿真；全部结果标注“揭盲后探索性”。
- 磁盘 ≤ 92 GB；每阶段自行放行 ≤ 3 次；脚本先提交再运行。

## 任务
- **W0 对表**：4 个视频对应窗、时间基准（仿真时间 vs 墙钟）、RTF p50/min、第 39 轮记录完备性核查。
- **W1 等待片段**：静止定义 `max|q̇| < 0.01 rad/s` 且持续 ≥ 0.3 s；4 个视频对应窗（含第 39 轮计分窗与 VIS-1 演示窗对照）逐段切分到 `a–g`（`a` 分拆 VisCDF 视点生成与 SCP），满足 `a+b+c+d+e+f+g = 片段长度`。
- **W2 全量汇总**：第 39 轮 `F3a'` / `F0L` / `Cand-AV-R` 各 58 窗（共 174 窗），运动/静止按模式拆、静止 `a–g` 占比（全量/到达/失败 + `F3a'` 对 `F0L` 配对）、REPAIR 片段时长/候选数/规划次数 p50/p95/max。
- **W3 参数表**：冻结版 `F3a'` 全部致等待定时器、超时与阈值（只读代码 + 运行时日志核实）。
- **W4 反事实上限**：`F3a'` 中位窗在 `d+f=0`、`a=0`、`c=0` 下可缩短时长（纯算术，不仿真）。
