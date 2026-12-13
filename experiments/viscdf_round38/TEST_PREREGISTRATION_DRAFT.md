# CAREPlanner GEN Test-Set Preregistration Draft (Round 38 P5)

> **STATUS: DRAFT ONLY — AWAITING EXPLICIT USER APPROVAL**
>
> This document is prepared solely as a post-gate preregistration draft after Round 38 P3 passed all preregistered selection and test-entry criteria (`DR-R38-P3-03`, `F3a'` frozen as `"测试候选"`). **Zero** of the 29 sealed GEN test scenes have been opened, listed, `stat`-ed, inspected, or executed. Unsealing the test set, running pre-launch endpoint screening, building the 3 candidate ablations, and launching any test window require explicit user approval.

---

## 1. Participating Arms (6 Arms)

All 6 arms share the identical frozen perception/mapping/execution/safety contract (`PROTOCOL_STANDING.md §2–§3`): 5 cm voxel grid, 2.5 cm ray sampling, 1,227-cell startup prior, 22-cell `FIXED_MOUNT` mask, controller `eb5c9ab8…`, 60 s simulation window, seed `2026112620`, brake layer OFF, signoff VBC `20 mm`, execution VBC `10 mm`, GCDF hard margin `0 mm`, UNKNOWN clearance `≥ 5 mm`, real-object clearance `≥ 5 mm`, and `0` contacts.

| # | Arm | Role | Manifest / Frozen SHA-256 | Diff Scope & Pre-Test Qualification |
|---|---|---|---|---|
| 1 | **`F3a'` (`F3ap`)** | **Test Candidate (`"测试候选"`)** | `22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab` (`DR-R38-P3-03` freeze receipt `0228bdd8…`, 26 verified binaries) | Already built, rehearsed (`R38_F3ap.json`), and frozen in Round 38. `F0L` base + VisCDF `V1` (`4f395926…`) + P2 occupied-metric QP + R38 final-iter `0.015 rad` trust-radius clamp; no RRT guidance bridge. |
| 2 | **`F0L`** | Frozen VisCDF Base | `34d54e811a44e36443ff3a85fc7a8c4f3483f9dc8726c7cebb901ededcae6fe9` | Frozen untouched (`PROTOCOL_STANDING.md §4`). VisCDF `V1` (`4f395926…`), legacy QP (no P2 occupied-metric QP / R38 trust-radius clamp). |
| 3 | **`EtP v14`** | Frozen External Baseline | `9fbc39e895e25530408fe74c8173157ec4795fe8ac8da3bfaf9dbd2a97f0420d` | Frozen untouched (`PROTOCOL_STANDING.md §4`), together with all runtime dependencies. |
| 4 | **`Cand-AV-R`** | Ablation: Random Viewpoint | *To be built & frozen on top of `F3a'`* | Exact diff from `F3a'`: enable `CARE_AV_RANDOM_VIEW=true` (seeded uniform random feasible viewpoint selection, mirroring frozen `AV-R` `cc0d8d23…`), preserving `F3a'` P2 occupied-metric QP + `0.015 rad` trust-radius clamp and VisCDF gradient guidance. |
| 5 | **`Cand-AV-O3S`** | Ablation: Raycast Viewpoint | *To be built & frozen on top of `F3a'`* | Exact diff from `F3a'`: enable sensor-only raycast O3S viewpoint scoring (`CARE_AV_O3S_ENABLED=true` at matched K budget, mirroring R36 `AV-O3S` `e10b304c…`), preserving `F3a'` P2 occupied-metric QP + `0.015 rad` trust-radius clamp. |
| 6 | **`Cand-AV-G`** | Ablation: No Gradient Guidance | *To be built & frozen on top of `F3a'`* | Exact diff from `F3a'`: enable `CARE_AV_GEOMETRIC_GUIDANCE=true` (disabling VisCDF gradient guidance, mirroring frozen `AV-G` `d932f360…`), preserving `F3a'` VisCDF `V1` viewpoint selection + P2 occupied-metric QP + `0.015 rad` trust-radius clamp. |

### Qualification Gate for Rebuilt Ablations (`Cand-AV-R`, `Cand-AV-O3S`, `Cand-AV-G`)
Before enrolling any test window, each of the 3 rebuilt ablations MUST pass:
1. **Source & binary diff audit**: verify only the designated ablation switch/scoring module differs from frozen `F3a'` (`22cdd037…`); zero changes to final checker, VBC, `h = 5 mm`, controller, or `F3a'` QP; register manifest SHA-256 and all 26 binary SHAs.
2. **Offline equivalence & runtime-matrix check**: dual-directory (`WT` + `ROOT`) fail-closed matrix test + no-Gazebo launch-chain dry-run.
3. **Scene 04 development rehearsal** (nonformal, 1 window per ablation): must pass trigger check (`ACT`: proving the ablated selector/guidance path executed as intended), armed `NOLEAK` proof (`0` forbidden reads), record qualification, and `0` contacts / clearances `≥ 5 mm`.

---

## 2. Test-Set Scope & Unified §11 Endpoint-Limit Screening

- **Test-Set Scope**: The **29 sealed GEN test scenes** (from the 39 accepted GEN scenes; the 10 development scenes `{04, 06, 16, 17, 19, 20, 25, 26, 36, 39}` and all 16 dev-C variants are excluded from test scoring).
- **Pre-Launch §11 Screening Gate (`experiments/viscdf_round38/goal_limit_gate38.py`, SHA `cef0fb2b…`)**:
  - Executed **once** across all 29 test scenes *prior to registering or launching any test window*, strictly independent of simulation outcomes.
  - Native execution limits: `[lo_urdf + 0.01, hi_urdf - 0.01]` rad (`[[-3.13, 3.13], [-2.29, 2.29], [-3.13, 3.13], [-2.64, 2.64], [-3.13, 3.13], [-3.13, 3.13], [-1.19, 1.19]]`).
  - Decision rule (identical to development set, `PROTOCOL_STANDING.md §11`):
    - `exceed_linf_rad == 0`: **`PASS_IN_BOUNDS`** — evaluate original `q_goal`.
    - `0 < exceed_linf_rad ≤ 0.01 rad` AND `ee_pos_shift ≤ 20 mm` AND `ee_ori_shift ≤ 0.20 rad`: **`CLAMP_AND_EVAL`** — clamp `q_goal` into native limits and evaluate normally across all 6 arms identically.
    - Otherwise (`exceed_linf_rad > 0.01 rad` OR EE shift `> 20 mm / 0.20 rad`): **`INVALID_GENERATION_EXCLUDE`** — automatically excluded pre-launch with frozen SHA-256 screening receipt before test order preregistration.
  - Let $N_{\text{valid}} \le 29$ denote the number of test scenes surviving §11 screening (`PASS_IN_BOUNDS` + `CLAMP_AND_EVAL`). All 6 arms are evaluated on the exact same $N_{\text{valid}}$ scenes.

---

## 3. Statistical Design & Multiplicity Control

### 3.1 Experimental Design
- **Synchronous Randomized-Block Design**: For every `(scene, repeat)` block ($N_{\text{valid}} \times R$ blocks total), the execution order of the 6 arms is uniformly permuted with fixed seed `2026112620`.
- **Order Lock**: The full `preregistration_TEST.json` (and its SHA-256) is frozen before formal window #1. If disk or wall-time truncation ever occurs, execution stops cleanly at a complete 6-arm block boundary so all 6 arms share identical evaluated blocks.

### 3.2 Metrics
- **Primary Metric**:
  - **Arrival rate**: indicator `reached ∈ {0, 1}` within the 60 s simulation window (aggregated per scene as scene arrival rate when $R > 1$).
- **Secondary Metrics**:
  1. **Arrival time (`arrival_sim_s`)**: evaluated on jointly-reached `(scene, repeat)` blocks via **geometric mean ratio** (`GM(F3a') / GM(comparator)`) and paired median difference (`[min, max]`).
  2. **Cumulative waiting time (`near_static_before_success_s`)**: paired difference reported both across all evaluated blocks and on jointly-reached blocks.
  3. **Target visibility / time-to-see-target**: 3 s selected-sensor visibility rate (`selected_sensor_3s` from `D4.json`) and time-to-first-target-observation (`s`).
- **Safety Invariants (Non-Compensatory Gates)**: `contacts == 0`, `unknown_min_m ≥ 5 mm`, `real_object_min_m ≥ 5 mm`, `NOLEAK == 100%`, `record_qualified == 100%` across every test window. Any contact or `< 5 mm` clearance triggers immediate online hard stop.

### 3.3 Prespecified Hypotheses, Tests & Bootstrap CIs
- **Prespecified Primary Contrasts (Family size $m = 5$)**:
  1. `F3a'` vs `F0L` (value of P2 occupied-metric QP + trust-radius fix over frozen base)
  2. `F3a'` vs `EtP v14` (comparison against external baseline)
  3. `F3a'` vs `Cand-AV-R` (value of VisCDF viewpoint selection over random selection)
  4. `F3a'` vs `Cand-AV-O3S` (value of differentiable VisCDF over raycast O3S selection)
  5. `F3a'` vs `Cand-AV-G` (value of VisCDF gradient guidance on top of `F3a'`)
- **Primary Inference (`PROTOCOL_STANDING.md §9`)**:
  - Scene-level exact two-sided sign test on paired scene arrival rates, accompanied by window-level discordant-pair exact sign test, with **Holm-Bonferroni** family-wise error rate control across the $m = 5$ primary contrasts ($\alpha = 0.05$).
- **Secondary Uncertainty Quantification**:
  - **10,000-replicate scene-cluster bootstrap** (fixed seed `2026112620`, resampling scenes with replacement to preserve within-scene correlation when $R > 1$) yielding 95% percentile CIs for arrival rate difference, joint arrival-time geometric mean ratio, cumulative wait difference, and visibility/time-to-see-target differences.

---

## 4. Window Counts, Disk Budget & Duration Estimates

Empirical per-window costs measured from Round 38 P3 (68 formal windows, 100% paper-retained):
- **Retired persistent storage**: `66.35 MB/window` mean (`~60–70 MB/window` planning band).
- **Transient live-window disk peak**: `+3.8 to +5.3 GB` above pre-launch baseline during active Gazebo/bag recording prior to paper retirement.
- **Wall time**: `~5.8–6.0 min/window` (`68 windows` completed in `~6h 50m` active execution).
- **Current project disk (post-Round 38)**: **`88.467 GB`** (project budget `100.0 GB`; standing launch gate `≤ 86.0 GB`, R38 gate `≤ 92.0 GB` / `98.0 GB` hard stop).

| Design Option | Formal Windows ($N_{\text{valid}} = 29$) | Nonformal Rehearsals | Retired Disk Growth (@ 66.4 MB/win) | Peak Live Transient | Pre-Test Disk Target (for 86 GB / 92 GB gate) | Estimated Formal Wall Time (@ 5.5–6.0 min/win) |
|---|---:|---:|---:|---:|---|---|
| **Option A: 1 rep / scene (Recommended Wave 1)** | **174** (29 × 1 × 6) | 3 (`Cand-AV-{R,O3S,G}`) | **~11.55 GB** (~10.4–12.2 GB) | +4.0–5.3 GB | **≤ 74.0 GB** (≤ 86 GB end) or **≤ 78.0 GB** (≤ 92 GB end) | **~16.0–17.4 hours** (+ ~2–3 h build/rehearsal) |
| **Option B: 2 reps / scene (Wave 1 + Wave 2)** | **348** (29 × 2 × 6) | 3 (`Cand-AV-{R,O3S,G}`) | **~23.10 GB** (~20.9–24.4 GB) | +4.0–5.3 GB | **≤ 62.0 GB** (single wave) or run in 2 waves of 174 windows | **~32.0–34.8 hours** (+ ~2–3 h build/rehearsal) |

*(If §11 screening excludes $k$ scenes as `INVALID_GENERATION_EXCLUDE`, formal windows scale down proportionally to $6 \times R \times (29 - k)$.)*

### Pre-Test Disk Remediation Plan (Required Before Any Test Launch)
Because post-Round 38 disk stands at `88.467 GB`, running 174 formal windows (`+11.55 GB` retired + `~5 GB` peak) requires executing the 6-step authorized §8 whitelist cleanup **before** opening the test campaign:
1. Inventory non-whitelisted superseded artifacts (including Round 38's preserved unarmed prearm-timeout abort `.runtime_tmp/c642r38p3f3abp1263028e1` ~1.76 GB once archived/approved, plus any non-whitelisted legacy raw/temp caches outside `PKG/v8`/`v9`/`v10` and Round 22–38 paper core zips).
2. Generate SHA-manifested deletion list, verify `PKG/v8` (94/94), `PKG/v9` (104/104), `PKG/v10` (120/120) read only whitelisted inputs, delete, verify 100% SHA match on package recomputation, and pass dual-dir launch-chain dry-run.
3. Also align `disk_watch_v2` / `round22_prearm` disk reserve thresholds cleanly with the approved test-round disk budget prior to slot 1.

---

## 5. Explicit Approval Gate

**This document is a preregistration draft only.** No test scene has been accessed or scheduled. Proceeding to Round 39 test execution requires explicit user sign-off on:
1. Approving unsealing of the 29 GEN test scenes and running `goal_limit_gate38.py` pre-launch screening;
2. Selecting **Option A (1 rep = 174 windows)** vs **Option B (2 reps = 348 windows, 2 waves)**;
3. Authorizing the pre-test §8 whitelist disk cleanup to bring disk below the required pre-launch target (`≤ 74 GB` for Option A under the 86 GB standing gate).
