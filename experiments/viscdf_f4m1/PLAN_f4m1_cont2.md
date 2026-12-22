# F4M-1 续二：清盘，核对运行时参数，单独测限速

- 开发窗已用 4/36，本轮剩余 32 窗。
- C0: 验证 D1 3 窗 bag vs float_map h 差值 ≤0.1 mm → 删 D1 3 窗/Q1 台架/零运动窗 + SIM-1/SPD-2/SPD-3/SPD-3'/F4M-1 非白名单原始数据，目标 <88.5 GB，前后清单+SHA 核对；实施新每窗磁盘规则（发车前 disk+1.5 <= 91.5 GB；无标记窗立刻删 float_map*.lz4blocks + 地图类数据；抽压缩最小集；完整 bag+physics 仅留未到达窗最多 2 个；标记窗全留并停机）。
- C1: 核对冻结与 f4m 实际加载 YAML/launch (文件:行)，起栈 rosparam dump 逐项对比 SPD-3 S2-1 与步骤 1 参数（重点加速度 [3,3,4,4,6,6,6]、信赖域 0.20、时域 1.0、min_replan_interval 0.10），并给 f4m 运行器加武装期参数门。
- C2: 冻结基线只改 0.5 rad/s (c5_5)、max_plan_duration=20s、参数门，跑 sc19 r1 & sc19 r2；任一窗卡 p2_occ_nonlinear_recheck 则停下报告机制 (文件:行) 不进 S1'。
- S1' / S2 / 最终: 沿用续一规则，失败窗最多重跑 2 次。
