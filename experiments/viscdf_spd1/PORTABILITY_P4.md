# SPD-1 P4：异机移植与一条命令启动说明（不安装任何包）

> 标注：`揭盲后探索性`（`post_unblinding_exploratory`）

## 1. 运行要求
- **推荐主运行版 `F3a′-S-cpu`（P2 优胜，V1/V2 均通过）**：
  - VisCDF 节点环境：`ncdf_l4c`（Python 3.10，`torch 2.11.0+cpu`），设备 `_device:=cpu`；
  - 线程限制：`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1`；
  - 核绑定：`taskset -c <2个独立物理P核>`（本机 i7-12700F 为 `12,14`；异机用 `lscpu -e` 选 2 个非仿真主核）；
  - GCDF 碰撞进程仍使用 `viscdf` 环境 + `cuda`（`torch 2.11.0+cu128`，CUDA 12.8，cuDNN 91900）；
  - 系统 ROS Noetic（`/opt/ros/noetic` + 工作区 `devel/setup.bash` + `/usr/lib/python3/dist-packages`）。
- **GPU 备选/参照 profile `F3a′-S`**：
  - VisCDF 节点环境：`viscdf`（`torch 2.11.0+cu128`，CUDA 12.8，cuDNN 91900），`_device:=cuda`，`NVIDIA_TF32_OVERRIDE=0`；
  - 同样**必须**设置 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1`（因 `viscdf` 内 `numpy 2.2.6` 链接 OpenMP BLAS，`OMP≥2` 会令 4×4 FK/射线计算退化 11–75×）。

## 2. 一条命令启动
```bash
# 使用推荐 F3a′-S-cpu profile 启动 VisCDF 节点或完整流程：
bash experiments/viscdf_spd1/launch_with_profile.sh \
  experiments/viscdf_spd1/profiles/F3ap_S_cpu.env \
  bash scripts/run_phase_e_case001_r1_mainline.sh
```
（换用 GPU profile 时将 `F3ap_S_cpu.env` 替换为 `F3ap_S_gpu.env` 即可。）

## 3. RTX 5090 兼容性判断（不安装）
- 实测本机 `viscdf` 环境 `torch 2.11.0+cu128`（CUDA 12.8）的 `torch.cuda.get_arch_list()` 为：
  `['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']`；
- **`sm_120` 已在列表内**，因此若目标 5090 机器安装相同 `torch 2.11.0+cu128`（驱动 ≥ 570 支持 CUDA 12.8），**可直接用于 GCDF GPU 进程及 VisCDF GPU profile**，无需更换 torch 主版本（若沿用 `F3a′-S-cpu`，VisCDF 本身仅依赖 CPU + `OMP=1`，5090 仅服务 GCDF 进程）。
