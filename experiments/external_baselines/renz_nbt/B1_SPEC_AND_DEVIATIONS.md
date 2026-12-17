# B1 清单：Renz NBT（ICRA 2025，`mhp4hri` commit `09925546`）

## 1. 原文要点
- **任务**：机械臂在线局部轨迹优化（Moving Horizon Planning），在趋向目标/参考的同时绕过障碍并主动观测固定兴趣点（`POI`，`poi_world`）周边的未知区域。
- **传感器**：腕部 1 台 RGB-D 相机（Azure Kinect，水平半角 37.5° / `cos≥0.79`，`far_dist=3.8 m`，经体素降采样 `0.01 m` 输入）。
- **地图**：`UFOMap`（`OccupancyMapColor`，分辨率 `0.01 m`），对 `POI` 周围半径 `1.0 m` 内随机采样 `num_startpoints=500` 个视点、每个发射射线（`infoGainKernel`）：未知格 `+1`、空闲格 `+occ`、占据格 `+(1-occ)` 并终止，输出均值信息分布点云 `MsgInfoPCLS`（缓冲 `buffer_size=10` 帧线性时间衰减）。
- **未知空间处理**：**仅作为信息增益奖励，不作碰撞约束/势场**；碰撞仅通过 `URCollisionPotentialMohri`（扩展二次势场 `w*((min(d,m)/m)-1)^2`，静态障碍 `w=50, margin=0.10 m`）与 `URCollisionConstraint`（`0.01 m`）规避已知/建图障碍。
- **求解器与频率**：`StructuredOptimalControlProblem` + **IPOPT**（`dt=0.1 s, n=21` 步即 2.0 s 视界，每周期 1 次 OCP、`max_wall_time=0.08 s`、30 迭代、`limited-memory` BFGS，约 10 Hz）。
- **关键参数**：`Q_stage=2.0`, `Q_final=50.0`, `R=1.0`, `w_gain=100.0`, IDW 幂 `p=2`, 速度 `|u|≤0.5 rad/s`, 加速度 `|ud|≤0.5/1.0 rad/s²`；信息代价 `w_gain / (factor * gain + eps)`。

## 2. 接入 CARE 环境改动登记表（不调参）
| 项目 | 标签 | 原文怎么做 | 我们怎么做 | 为什么 |
|---|---|---|---|---|
| 机械臂与求解器 | **必要** | 6-DoF UR10 运动学/胶囊 + IPOPT (`dt=0.1, n=21`) | 换为冻结 7-DoF CARE URDF 运动学/连杆基元与关节限位（含 0.01 rad 裕度）；保留完全一致的 IPOPT (`3.14.19`) OCP、网格、Mohri 势场与信息增益公式 | 平台为 7-DoF CARE 臂，原 UR10 硬编码不可直接运行 |
| 60 s 窗口与输出接口 | **忠实** | 连续运行至手动停机，直接发关节指令 | 接入冻结预武装与 60 s 窗口计时，100 Hz 输出速度至 `/care_planner/execution/tracker_velocity_desired`（经冻结限速器），同记参考流供取证 | 遵循《外部方法接入说明》，与主线评测契约一致 |
| 停止条件 | **必要** | 无明确到达停机判据（探索任务常驻） | 满足冻结到点容差且保持稳定时发零速并结束，否则 60 s 截断 | 适配 CARE 点到点到达任务与 60 s 窗规则 |
| 地图输入与障碍提取 | **必要** | `UFOMap` 1 cm 接收 RGB-D 点云，障碍由独立列表给出 | 用原生 8 路 ToF 实时写入 5 cm 体素占据图（严格 NOLEAK），占据格作为静态障碍点进入 Mohri 势场，未知格按 `infoGainKernel` 算信息分布 | 无真值障碍列表，须从在线 ToF 感知建图 |
| **未知空间碰撞处理** | **有争议** | UNKNOWN 仅算信息增益，不进碰撞势场/约束 | **候选**：(A) 原文默认：UNKNOWN 仅作信息增益，仅避 OCCUPIED；(B) 保守：UNKNOWN 与 OCCUPIED 同进 Mohri 势场；(C) 分层：仅对臂周 0.15 m 内 UNKNOWN 加软势场 | 影响安全与可通行性；B3 冒烟先用 **(A)**，正式对比前待定 |
| **8 路 ToF 信息增益建模** | **有争议** | 单一末端相机 `T_ee*T_cam`（`cos≥0.79`） | **候选**：(A) 原文默认：仅用最末连杆单路 ToF（`sensor 7`，对应原单相机模型）；(B) 8 路连杆 ToF 视场增益求和/取大；(C) 8 路建图 + 末端虚拟相机算信息增益 | 平台为 8 路连杆 ToF 而非单腕相机；B3 冒烟先用 **(A)**，正式对比前待定 |
| **POI 与探索权重切换** | **有争议** | 固定 `POI`，全程常值 `w_gain=100` | **候选**：(A) 原文默认：`POI=EE(q_goal_eval)`，全程固定 `w_gain=100`；(B) 目标邻域已知后 `w_gain→0`；(C) 沿当前末端到目标线段动态前移 `POI` | 探索项在到达阶段可能拉偏终点；B3 冒烟先用 **(A)**，正式对比前待定 |
