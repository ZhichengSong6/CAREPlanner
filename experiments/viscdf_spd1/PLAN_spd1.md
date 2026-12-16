# SPD-1：VisCDF 改用 GPU（F3a′-S）

> **所有结果均标注：`揭盲后探索性`（`post_unblinding_exploratory`）**
> **所有 dev 在线窗均标注：`演示重跑，不计分`**
> 计划时间：2026-12-16（北京时间）
> 工作树：`/home/zhicheng/Project/CAREPlanner/.worktrees/viscdf-paper-round26`（分支 `research/viscdf-paper-round36`）
> 输出目录：`/home/zhicheng/Project/CAREPlanner/outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/viscdf_spd1`

## 目标与硬规则
- 做一个只改运行配置的版本 `F3a′-S`：VisCDF 视点生成在 GPU（`viscdf` + `_device:=cuda` + `NVIDIA_TF32_OVERRIDE=0`）上算，CPU 部分限制线程数（并可选绑核）。同时备选 `F3a′-S-cpu`。
- **绝不修改任何规划代码、VisCDF 代码或算法参数**，只新增启动 profile 文件与 SPD-1 评测脚本。
- **不下载、不安装任何包**；缺依赖立即停下报告。
- **不碰测试场景**；P3 仅用 3 个 REPAIR 多的 dev 场景（演示重跑，不计分）。
- **磁盘 ≤ 92 GB**；每窗原始流提取汇总后即刻按保留规则清理（如发生安全事件/接触则保留原始流并立即停下等用户）。
- 自放行每阶段 ≤ 3 次；硬清单触发（接触、离 UNKNOWN < 5 mm、离真实物体 < 5 mm、冻结/受保护 SHA 不符）立即停下等用户。
- 冻结版 `F3a′ (22cdd037…)` 与第 39 轮数据运行前后各核对一次 SHA。

## 阶段计划
- **P0 事实核对（只读）**：核查冻结版 VisCDF/GCDF 环境与设备、CPU 历史原因、`viscdf` 环境版本/`arch_list`/逐包 import、同一 V1 checkpoint (`4f395926…`) 100 个固定随机输入在两环境的前向最大差。
- **P2 离线等价性与速度**：
  - 重放第 39 轮 `F3a′` 全部 340 次调用：`CPU-12`（参考）、`CPU-2`（绑核）、`CPU-4`（绑核）、`GPU+CPU2`、`GPU+CPU4`（均加 `NVIDIA_TF32_OVERRIDE=0`）；报 p50/p95/max、分支轨迹 `max|dq|`、首分支同比例、最终同比例（口径同 X2）及差异大小（关节距离与可见性得分差、是否均过 FOV/LOS）。
  - 负载组：Gazebo 空跑一个 dev 场景并开着 GCDF 进程，参考配置 + 最优 2 个配置各测 40 次，并报 GPU 显存与占用率。
- **P1 实现 profile**：根据 P2 最优线程数与绑核写出 `F3a′-S` 与备选 `F3a′-S-cpu` profile；登记指纹（`F3a′ 22cdd037… + profile SHA`）；记录冻结版与第 39 轮数据运行前 SHA。
- **P3 在线 dev 检查（不计分，12 窗）**：选 3 个 REPAIR 多的 dev 场景，`F3a′` 现配置与 `F3a′-S` 各跑 2 次（交错运行），逐窗报调用墙钟/仿真 p50/p95/max、调用期 RTF、整窗 RTF、REPAIR 静止、总用时、到达、接触、min UNKNOWN、min 物体。运行结束后核对冻结版与第 39 轮数据 SHA。
- **P4 移植准备（不安装）**：写出异机一条命令启动说明与环境要求；根据 `arch_list` 判定 5090 (`sm_120`) 是否可直接用。

## 验收标准（V1–V7）
- V1 等价：≥95% 调用最终视点关节距离 ≤ 1e-3 rad，其余均过相同 FOV/LOS 检查并列出差异。
- V2 离线负载速度：`F3a′-S` 单次墙钟 p95 ≤ 1.0 s，max ≤ 2.0 s。
- V3 在线：单次墙钟 p95 ≤ 1.0 s；同场景 REPAIR 静止中位数至少减少 50%；|调用期 RTF − 整窗 RTF| ≤ 0.1。
- V4 安全：不出现现配置没有的接触或近距事件；任何接触按 `map_rule_free` 分类并硬停。
- V5 不退化：每场景到达次数不少于现配置。
- V6 冻结：冻结版与第 39 轮数据 SHA 前后一致，`F3a′-S` 指纹已登记。
- V7 磁盘：≤ 92 GB。
