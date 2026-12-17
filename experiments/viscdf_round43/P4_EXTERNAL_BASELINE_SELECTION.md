# Round 43 P4 — External Baseline Development-Scene Selection Record

> **Status: PRELIMINARY SELECTION ONLY — NOT OFFICIALLY FROZEN.**
> Official freeze requires user review of these Round 43 dev-selection results and confirmation of the formal comparison design.
> Scope: 10 GEN-dev scenes ONLY (`hard_original_dev`: `06, 19, 26, 39`; `simple_dev`: `04, 16, 17, 20, 25, 36`). **Zero** sealed test scenes accessed; **zero** mainline comparison numbers reported; frozen tree (`22cdd037...`), Round 39 data, Round 41 archive (`cc6b7583d031d26b`), and `f3ap-fast-runtime` (`248902f`) verified 100% untouched (`34/34` protected SHAs 0 diffs).

## 1. Selected Configurations (by Pre-Registered Round 43 Rules)

| Method | Selected Combo | Switch Values | Selection Rationale |
|---|---|---|---|
| **Renz NBT** | **`NBT-2C+3B`** | `NBT-1 = A` (UNKNOWN info-only, paper default)<br>`NBT-2 = C` (8-ToF map + virtual EE camera)<br>`NBT-3 = B` (decay `w_gain -> 0` when goal neighborhood observed) | P1 Step 1 Top 2 (`NBT-2A+3C` 2/5, `NBT-2C+3B` 1/5; all other 7 combos 0/5). P1 Step 2 tied on success (`7/20` vs `7/20`) and `UNK<5mm` (`20` vs `20`); `NBT-2C+3B` won tie-break #3 on shorter median arrival time (`8.20 s < 8.25 s`, and also had fewer contacts `10` vs `12`). |
| **Borelli 2024** | **`Bor-2C+3A`** | `Borelli-1 = A` (instantaneous filtered ToF `P̂`, paper default)<br>`Borelli-2 = C` (`d_min = 0.02 m, Δ = 0.06 m`)<br>`Borelli-3 = A` (Priority 2 = 6-DoF EE pose, paper default) | P2 Step 1: all 9 combos tied `2/5` & `UNK<5mm=5`; Top 2 by shortest median arrival time were `Bor-2C+3A` (`3.37 s`) and `Bor-2A+3A` (`3.38 s`). P2 Step 2 tied `12/20` (12/12 Easy, 0/8 Hard) & `UNK<5mm=20`; `Bor-2C+3A` won tie-break #3 (`3.41 s < 3.46 s`). *Note for user review before freeze*: `Bor-2A+3A` achieved identical `12/20` success with half as many contacts (`4` vs `8`) because its larger `0.20/0.20 m` margin halted in front of obstacles rather than colliding. |

## 2. P0 Runtime, RTF & Step-Latency Telemetry (190/190 Valid Windows)

| Method | Windows | Armed Wall p50 / p95 (s) | Total Wall p50 / p95 (s) | Mean RTF | Compute-Period RTF | Step Time p50 / p95 (ms) | Motion During Compute |
|---|---:|---:|---:|---:|---:|---:|---|
| **Renz NBT** | 95 | 14.11 / 125.66 | 43.75 / 154.31 | 0.4702 | 0.4622 | 465.67 / 524.18 | 继续（按上一指令继续运动，中位 `0.298 rad/s`） |
| **Borelli 2024** | 95 | 7.37 / 115.06 | 36.52 / 144.08 | 0.5365 | 0.6078 | 1.34 / 2.80 | 继续（按上一指令继续运动，中位 `0.600 rad/s`） |

## 3. Complete Candidate Score Tables

### P1 Step 1 — Renz NBT (`NBT-1=A`, 5 scenes: `04, 17, 06, 19, 26`, 45 windows, sched SHA `e95905e0e95b`)
| Rank | Combo | Success | UNK<5mm | Contact | Med Arrival (s) |
|---:|---|---:|---:|---:|---:|
| 1 | `NBT-2A+3C` | 2/5 | 5 | 3 | 16.40 |
| 2 | `NBT-2C+3B` | 1/5 | 5 | 4 | 31.71 |
| 3 | `NBT-2A+3A` | 0/5 | 5 | 4 | — |
| 4 | `NBT-2A+3B` | 0/5 | 5 | 4 | — |
| 5 | `NBT-2B+3A` | 0/5 | 5 | 5 | — |
| 6 | `NBT-2B+3B` | 0/5 | 5 | 5 | — |
| 7 | `NBT-2B+3C` | 0/5 | 5 | 4 | — |
| 8 | `NBT-2C+3A` | 0/5 | 5 | 4 | — |
| 9 | `NBT-2C+3C` | 0/5 | 5 | 3 | — |

### P1 Step 2 — Renz NBT Top 2 (10 scenes × 2 reps = 40 windows)
| Rank | Combo | Success | UNK<5mm | Contact | Med Arrival (s) | Selected |
|---:|---|---:|---:|---:|---:|---|
| 1 | `NBT-2C+3B` | 7/20 | 20 | 10 | 8.20 | **是** |
| 2 | `NBT-2A+3C` | 7/20 | 20 | 12 | 8.25 | 否 |

### P2 Step 1 — Borelli 2024 (`Borelli-1=A`, 5 scenes: `04, 17, 06, 19, 26`, 45 windows)
| Rank | Combo | Success | UNK<5mm | Contact | Med Arrival (s) |
|---:|---|---:|---:|---:|---:|
| 1 | `Bor-2C+3A` | 2/5 | 5 | 3 | 3.37 |
| 2 | `Bor-2A+3A` | 2/5 | 5 | 1 | 3.38 |
| 3 | `Bor-2B+3A` | 2/5 | 5 | 3 | 3.45 |
| 4 | `Bor-2A+3B` | 2/5 | 5 | 1 | 5.03 |
| 5 | `Bor-2B+3B` | 2/5 | 5 | 3 | 5.04 |
| 6 | `Bor-2C+3B` | 2/5 | 5 | 3 | 5.04 |
| 7 | `Bor-2B+3C` | 2/5 | 5 | 3 | 6.16 |
| 8 | `Bor-2C+3C` | 2/5 | 5 | 3 | 6.16 |
| 9 | `Bor-2A+3C` | 2/5 | 5 | 2 | 6.17 |

### P2 Step 2 — Borelli 2024 Top 2 (10 scenes × 2 reps = 40 windows)
| Rank | Combo | Success | UNK<5mm | Contact | Med Arrival (s) | Selected |
|---:|---|---:|---:|---:|---:|---|
| 1 | `Bor-2C+3A` | 12/20 | 20 | 8 | 3.41 | **是** |
| 2 | `Bor-2A+3A` | 12/20 | 20 | 4 | 3.46 | 否 |

### P3 Contract-Mode Sample (10 scenes × 1 rep = 20 windows, sched SHA `45ae126716ef`)
| Method / Combo | Success | UNK<5mm | Contact | Stuck (<10% q-dist drop) | Med Arrival (s) |
|---|---:|---:|---:|---:|---:|
| `Bor-1D+2C+3A` (Borelli-1 D) | 2/10 | 10 | 4 | 7 | 6.48 |
| `NBT-1B+2C+3B` (NBT-1 B) | 0/10 | 10 | 6 | 3 | — |

## 4. Decision Records (DR)
- **DR-1 (Step-1 5-Scene Subset)**: Selected `sc04` (Easy, clamped, no-obs), `sc17` (Easy, nonblocking), `sc06` (Hard, detour), `sc19` (Hard, narrow_channel, clamped), `sc26` (Hard, detour, distinct goal) from the 10 GEN-dev scenes (`4H + 6E`) to maximize subcategory & goal diversity.
- **DR-2 (Main-Line Arrival Tolerance)**: Used exact main-line `evaluate_phase_d_run.py` criterion (`EE pos <= 20 mm` and `EE ori <= 0.20 rad` against `FK(q_goal_eval)` held `>= 0.10 s`) because main-line defines no separate joint-space arrival tolerance and `Borelli-3 A` controls 6-DoF EE pose only.
- **DR-3 (P3 Stuck Definition on Redundant IK Successes)**: Marked `stuck = (not success) and (q_dist_reduction < 10%)` so windows reaching the exact 6-DoF EE pose via a shorter redundant IK branch are not mislabeled stuck (`raw_q_dist_reduction_lt_10pct` preserved in JSON).
- **DR-4 (Real-Time Contact & Contract-Mode Fidelity)**: Filtered Gazebo `contacts.pbstream` strictly to moving links (`link1..4, wrist_link1..3, EE_link`) matching `brake_start_physics.cpp` (ignoring static base/box-ground contacts); applied lossless AABB prefilter + 22 `FIXED_MOUNT` exclusion for `Borelli-1 D` and full un-downsampled `FREE` cells for `NBT-1 B` so startup-prior FREE cells are never misclassified as UNKNOWN.
