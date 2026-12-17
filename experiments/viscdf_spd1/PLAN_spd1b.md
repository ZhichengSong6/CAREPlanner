# SPD-1b：F3a′-S-cpu 在线验证（接 SPD-1）

> **所有结果均标注：`揭盲后探索性`（`post_unblinding_exploratory`）**
> **所有在线 dev 窗均标注：`演示重跑，不计分`**
> 计划时间：2026-12-17（北京时间）
> 候选版本：`F3a′-S-cpu`（profile `experiments/viscdf_spd1/profiles/F3ap_S_cpu.env`，SHA `a6414c92…`，指纹 `9ccf8dd3…`）
> 输出目录：`/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_spd1b`

## 硬规则
- 不改规划代码、VisCDF 代码、冻结树及第 39 轮产物；不装包；不碰测试场景。
- 磁盘不超过 92 GB；硬清单照旧（接触、离 UNKNOWN < 5 mm、离真实物体 < 5 mm、SHA 不符立即停下）。
- 本轮为新阶段，自放行额度重置为 3 次；Q0 补丁计为第 1 次（用户已批准）。

## 任务清单
- **Q0 修评测脚本**：在 `spd1_p3_runner.py` 评测/收尾链路启用 `p3_filter_history37.enable()` 并跳过 `SPD1_DEV` 窗对已删 R22 `native_original.zip` 的历史 `rehearsal_qualification.cycles` 读取；记录补丁 SHA；先不开仿真空跑整条流程；复核 slot 0 结果与 SPD-1 完全一致（`1.38/4.31/4.79 s`、`21.48 s`、`24.59 mm`、`27.09 mm`）。
- **Q1 重复跑基线与剪枝归因（离线）**：340 次调用上 `CPU-12` 重放两遍、`CPU-1-pin` 重放两遍（采用冻结在线真实环境参数 `CARE_TASK_FIRST_RESEARCH=true`, `CARE_COMPLETION_PRUNE_ENABLED=true`, `CARE_TASK_POSE_RANKING=true`, `CARE_REPAIR_UNKNOWN_SOFT=true`，并同时归因 SPD-1 P2 差异）；逐个归因跨配置差异，统计 R39 在线与离线 `CPU-1-pin` 剪枝触发次数，列出 `win_fraction`、`ros_per_wall_s`、`CARE_TASK_FIRST_RESEARCH` 来源。
- **Q2 在线 11 窗**：补齐 `sc06` / `sc19` / `sc39-B1` × (`F3a′` 现配置 vs `F3a′-S-cpu`) × 2 次共 12 窗（含已完成 slot 0），每窗报全部 P3 字段 + 剪枝次数；在清理原始流前顺带计算 WAIT-1 `a–g` 归因以备 V3 不过时直接输出。

## 验收（V1′、V2–V7）与判定
- V1′：首分支 100%，分支轨迹 `max|dq| ≤ 1e-5 rad`；跨配置最终差异率 ≤ `CPU-12` 重复跑差异率 + 2 个百分点；无法归因数 = 0。
- V3：`F3a′-S-cpu` 6 窗合计调用墙钟 p95 ≤ 1.0 s；每场景 REPAIR 静止中位数比现配置至少少 50%；`|调用期 RTF − 整窗 RTF| ≤ 0.1`。
- V4 安全 / V5 不退化 / V2, V6, V7 复核。
