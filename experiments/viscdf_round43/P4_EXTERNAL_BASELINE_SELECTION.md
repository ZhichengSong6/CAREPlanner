# Round 43 / 43b P4 — External Baseline Development-Scene Selection Record (Revised Q1)

> **Status: PRELIMINARY SELECTION ONLY — NOT OFFICIALLY FROZEN.**
> Official freeze requires user review of Round 43/43b results and confirmation of the formal comparison design.
> Scope: 10 GEN-dev scenes ONLY (`hard_original_dev`: `06, 19, 26, 39`; `simple_dev`: `04, 16, 17, 20, 25, 36`). **Zero** test simulations launched; **zero** mainline comparison numbers reported; frozen tree (`22cdd037...`), Round 39 data, Round 41 archive (`cc6b7583d031d26b`), and `f3ap-fast-runtime` (`248902f`) verified 100% untouched (`34/34` protected SHAs 0 diffs).

## 0. Q1 Revision Note (Tie-Break Rule Correction)
- **Original Round 43 Tie-Break Rule**: `success_rate -> UNK<5mm windows -> median arrival time`. Under this rule, all 20/20 windows entered `UNK<5mm` and Borelli's top 2 tied on arrival (`12/20` vs `12/20`), so the tie broke on a 0.05 s median-time difference (`3.41 s` vs `3.46 s`), selecting `Bor-2C+3A` despite it having **double the contacts** (`8/20` vs `4/20`).
- **Revised Q1 Tie-Break Rule (User-Approved)**: **`到达率 → 接触少 → 用时`** (`success_rate DESC -> contact_windows ASC -> median_arrival_s ASC`).
- **Revised Preliminary Selections**:
  - **Renz NBT**: **`NBT-2C+3B`** (**unchanged** — tied `7/20` with `NBT-2A+3C`, fewer contacts `10/20 < 12/20`, and shorter arrival `8.20 s < 8.25 s`).
  - **Borelli 2024**: **`Bor-2A+3A`** (**revised from `Bor-2C+3A`** — tied `12/20`, half as many contacts `4/20 < 8/20`, median arrival `3.46 s`, AND retains both original paper defaults `d_min=0.20 m / Δ=0.20 m` and 6-DoF EE Priority 2).
- Original-rule results (`Bor-2C+3A` and `P3` `Bor-1D+2C+3A`) are preserved verbatim below for full audit transparency.

## 1. Selected Configurations (Revised Q1 Rule vs Original Rule)

| Method | Revised Q1 Selection | Original R43 Selection | Revised Switch Values | Selection Rationale |
|---|---|---|---|---|
| **Renz NBT** | **`NBT-2C+3B`** | `NBT-2C+3B` (unchanged) | `NBT-1 = A` (UNKNOWN info-only, paper default)<br>`NBT-2 = C` (8-ToF map + virtual EE camera)<br>`NBT-3 = B` (decay `w_gain -> 0` when goal neighborhood observed) | P1 Step 1 Top 2 (`NBT-2A+3C` 2/5, `NBT-2C+3B` 1/5). P1 Step 2 tied `7/20` vs `7/20`; `NBT-2C+3B` wins on fewer contacts (`10 < 12`) AND shorter arrival (`8.20 s < 8.25 s`). |
| **Borelli 2024** | **`Bor-2A+3A`** | `Bor-2C+3A` (superseded) | `Borelli-1 = A` (instantaneous filtered ToF `P̂`, paper default)<br>`Borelli-2 = A` (`d_min = 0.20 m, Δ = 0.20 m`, paper default)<br>`Borelli-3 = A` (Priority 2 = 6-DoF EE pose, paper default) | P2 Step 2 tied `12/20` (12/12 Easy, 0/8 Hard); under revised tie-break (`到达率 → 接触少 → 用时`), `Bor-2A+3A` wins decisively on contacts (`4/20 < 8/20`) and preserves original paper defaults. |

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
| Rank (Q1 Revised) | Combo | Success | UNK<5mm | Contact | Med Arrival (s) | Original Rule | Revised Q1 Selection |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | `Bor-2A+3A` | 12/20 | 20 | 4 | 3.46 | 否 (Rank 2) | **是（更正后预选）** |
| 2 | `Bor-2C+3A` | 12/20 | 20 | 8 | 3.41 | 是 (Rank 1) | 否（原规则保留） |

### P3 & Q5 Contract-Mode Samples (10 scenes × 1 rep each)
| Method / Combo | Success | UNK<5mm | Contact | Stuck (<10% q-dist drop) | Med Arrival (s) | Graded UNKNOWN (Start / Min Signed / <5mm Dur / Cube Motion) |
|---|---:|---:|---:|---:|---:|---|
| `Bor-1D+2A+3A` (Q5, revised selection) | 0/10 | 0 | 0 | 5 | — | `100.00 mm` / `+61.70 / +52.05 mm` / `0.00 / 0.00 s` / `0.00 s` |
| `Bor-1D+2C+3A` (P3, original rule) | 2/10 | 10 | 4 | 7 | 6.48 | `100.00 mm` / `0.00 mm` (clamped; raw trace cleaned per R43 Task R) |
| `NBT-1B+2C+3B` (P3, unchanged) | 0/10 | 10 | 6 | 3 | — | `100.00 mm` / `0.00 mm` (clamped; raw trace cleaned per R43 Task R) |

## 4. Decision Records (DR)
- **DR-1 (Step-1 5-Scene Subset)**: Selected `sc04` (Easy, clamped, no-obs), `sc17` (Easy, nonblocking), `sc06` (Hard, detour), `sc19` (Hard, narrow_channel, clamped), `sc26` (Hard, detour, distinct goal) from the 10 GEN-dev scenes (`4H + 6E`) to maximize subcategory & goal diversity.
- **DR-2 (Main-Line Arrival Tolerance)**: Used exact main-line `evaluate_phase_d_run.py` criterion (`EE pos <= 20 mm` and `EE ori <= 0.20 rad` against `FK(q_goal_eval)` held `>= 0.10 s`) because main-line defines no separate joint-space arrival tolerance and `Borelli-3 A` controls 6-DoF EE pose only.
- **DR-3 (P3 Stuck Definition on Redundant IK Successes)**: Marked `stuck = (not success) and (q_dist_reduction < 10%)` so windows reaching the exact 6-DoF EE pose via a shorter redundant IK branch are not mislabeled stuck (`raw_q_dist_reduction_lt_10pct` preserved in JSON).
- **DR-4 (Real-Time Contact & Contract-Mode Fidelity)**: Filtered Gazebo `contacts.pbstream` strictly to moving links (`link1..4, wrist_link1..3, EE_link`) matching `brake_start_physics.cpp` (ignoring static base/box-ground contacts); applied lossless AABB prefilter + 22 `FIXED_MOUNT` exclusion for `Borelli-1 D` and full un-downsampled `FREE` cells for `NBT-1 B` so startup-prior FREE cells are never misclassified as UNKNOWN.
