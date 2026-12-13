# CAREPlanner GEN Sealed Test-Set Final Preregistration (Round 39 P3 — LOCKED)

> **STATUS: FINAL PREREGISTRATION — COMMITTED AND LOCKED BEFORE ANY SEALED TEST FILE ACCESS**
>
> At the time of git commit and `STUDY/viscdf_round39/PREREG/prereg_lock.json` creation:
> - **Zero (`0`)** of the 29 sealed GEN test scene files have been opened, read, listed, or `stat`-ed (`TESTLOG/test_file_access.jsonl`: `test_file_access_count == 0`).
> - **Zero (`0`)** formal Round 39 test windows have been launched (`LC/round39.json`: `formal=0/360`, `nonformal=9/15`).
> - After this git commit, `TEST_PREREGISTRATION_FINAL.md`, `goal_limit_gate39.py`, `stratify_test39.py`, and `p5_test_analysis39.py` are **strictly immutable** and MUST NOT be edited.

---

## 1. Participating Arms (5 Frozen Arms) & EtP v14 Qualification Outcome

All 5 participating arms share the identical frozen perception, mapping, execution, and safety contract (`PROTOCOL_STANDING.md §2–§3`):
- **Map & Prior**: 5 cm voxel grid (`38×38×23`), 2.5 cm ray sampling, 1,227-cell startup prior, 22-cell `FIXED_MOUNT` mask.
- **Controller & Window**: Stock velocity controller fingerprint `eb5c9ab81f15e46b4464e00e53ab278527ca4ac928937d2fb01bf8ba11df6edd` (`controller/baseline.json` SHA `e87a412629f684f7a74518ebd7fb1c95ab28e9731bdc4b0b42fdb559b91eff2d`), 60 s simulation window, fixed seed `2026112620`, brake layer OFF.
- **VisCDF Model**: Frozen `V1` checkpoint `final.pt` SHA `4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002`.
- **Safety Contract (Non-Compensatory)**: Signoff VBC `20 mm`, execution VBC `10 mm`, GCDF hard margin `0 mm`, UNKNOWN clearance `≥ 5 mm`, real-object clearance `≥ 5 mm`, `0` contacts, armed `NOLEAK == 100%`.

### 1.1 Participating Test Arms (5 Arms)

| # | Arm (`user_stack`) | Role | Frozen Manifest File & Full SHA-256 | Qualification Receipt & SHA-256 | Diff Scope (26/26 Binaries Verified) |
|---|---|---|---|---|---|
| 1 | **`F3a′` (`F3ap`)** | Primary Test Candidate | `native_F3ap_scope2.json`<br>`22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab` | `R38/qualification/R38_F3ap.json`<br>`baac674048026fcc5763157675547b61c84a256102519da0f5493b63660f0322` | `F0L` + VisCDF `V1` + P2 occupied-metric QP + R38 `0.015 rad` final-iter trust-radius clamp; no RRT guidance bridge. |
| 2 | **`F0L` (`F0L`)** | Frozen Base Comparator | `native_F0L_scope2.json`<br>`34d54e811a44e36443ff3a85fc7a8c4f3483f9dc8726c7cebb901ededcae6fe9` | `R34/qualification/R34_F0L.json`<br>`2eef6e2b81b1d855a0d8e0f1deeb2887539a8fc6ac87756e4450c52e59e36e42` | Frozen untouched (`PROTOCOL_STANDING.md §4`). VisCDF `V1` + legacy QP. |
| 3 | **`Cand-AV-R`** | Ablation: Random Viewpoint | `native_Cand-AV-R_scope2.json`<br>`365e54b5c0cb8240448f78ddf63bb01761ee154a0657f6df88895a4fed88e905` | `R39/qualification/R39_Cand-AV-R.json`<br>`960f7909da029b3e97381f1384e85a91e1a91dc0860e974e2b0848b51b666194` | 26/26 binaries & source byte-identical to `F3a′`; runtime switch `CARE_AV_RANDOM_VIEW=true` (`selection_VisCDF_queries=0`, `V1` guidance + P2 QP intact). Rehearsed on Scene 04 (`43.07 s`, `0` contacts, `NOLEAK` PASS). |
| 4 | **`Cand-AV-O3S`** | Ablation: Raycast Viewpoint (`K=4`) | `native_Cand-AV-O3S_scope2.json`<br>`3c223cacd7dd9ef69ac507019e504f4a179d44e947c3a675d555d84a4751a43a` | `R39/qualification/R39_Cand-AV-O3S.json`<br>`18ee7c53a32aca4a06d6c04bdb07388539f75dea16cbed816b715a566e19ce71` | 26/26 binaries byte-identical to `F3a′`; only the 8 whitelisted O3S viewpoint files differ (byte-identical to frozen `AV-O3S`, prebuilt `.so`, `K=4`, `OMP_NUM_THREADS=1`, `V1` guidance + P2 QP intact). Rehearsed on Scene 04 (`19.09 s`, `0` contacts, `NOLEAK` PASS). |
| 5 | **`Cand-AV-G`** | Ablation: No Gradient Guidance | `native_Cand-AV-G_scope2.json`<br>`c9a587c356e7fdd3ce78ad601574138a04d9807dfc46e8de5902f3a15b880127` | `R39/qualification/R39_Cand-AV-G.json`<br>`538ef0a6a8ed88b11ebe79b4e4ba495c8bb49a658467a4fb2df917242eaafb73` | 26/26 binaries & source byte-identical to `F3a′`; runtime switch `CARE_AV_GEOMETRIC_GUIDANCE=true` (`guidance_VisCDF_queries=0`, `V1` selection + P2 QP intact). Rehearsed on Scene 04 (`19.65 s`, `0` contacts, `NOLEAK` PASS). |

### 1.2 Excluded Arm: `EtP v14` (Appendix Only)

- **Pre-Launch Locked Rule**: `STUDY/viscdf_round39/DR/etp_qual_rule.json` (SHA `18060a3bacc3c9afaf33cf029fbdaaf5fc216c3de7b5da4b03d9b363c790b117`, locked before any EtP launch): frozen `EtP v14` (`9fbc39e895e25530408fe74c8173157ec4795fe8ac8da3bfaf9dbd2a97f0420d`) enters P4 test iff `qualified_count >= 3 / 6` across the 6 simple development scenes `{04, 16, 17, 20, 25, 36}`.
- **Observed Result**: `qualified_count = 2 / 6 < 3 / 6` (`reached_count = 1 / 6`; scenes `16, 17, 20, 25` diagnostically aborted with `EtP_actor_exception: RuntimeError('Future/different native map')`; scenes `04, 36` qualified with `0` arrivals; `0` contacts, clearances `≥ 13.29 mm`).
- **Frozen Exclusion Receipts**:
  - `STUDY/viscdf_round39/P2/etp_v14_qualification.json` SHA `5d562686580b7bcd7eaaf1a6213a343f3cc0f12b723581adc34433f59764b7dc`
  - `STUDY/viscdf_round39/qualification/R39_EtP.json` SHA `669e845a52ade5d4cf9878fab49d418d917f0e9c00fd05dcc7bf59679e004d3c`
- **Disposition**: `EtP v14` is **excluded from P4 formal test execution** and reported in the paper appendix only (`PLAN_r39.md P2`).

---

## 2. Sealed Test-Set Scope & Unified §11 Endpoint-Limit Screening (`GOALGATE`)

- **Scope**: The **29 sealed GEN test scenes** (`{01..39} \ {04, 06, 16, 17, 19, 20, 25, 26, 36, 39}`).
- **Screening Script**: `experiments/viscdf_round39/goal_limit_gate39.py` (SHA locked in §8), implementing `PROTOCOL_STANDING.md §11` (identical rule verified on all 26 dev layouts in `p1_goal_gate_dev_reverify.json` SHA `64e0d15e9a1239554169e3977eca66c0404736d56c7f487ed57cf38d81dbe5d0`: `14 PASS_IN_BOUNDS`, `12 CLAMP_AND_EVAL`, `0 INVALID_GENERATION_EXCLUDE`).
- **Exact Decision Rule**:
  - Native execution limits: `[lo_urdf + 0.010, hi_urdf - 0.010] rad` (`[[-3.13, 3.13], [-2.29, 2.29], [-3.13, 3.13], [-2.64, 2.64], [-3.13, 3.13], [-3.13, 3.13], [-1.19, 1.19]]`).
  - Compute joint-space L∞ exceedance `exceed_linf = max_j max(0, lo_eff_j - q_goal_j, q_goal_j - hi_eff_j)` and URDF FK end-effector shift `(ee_pos_shift, ee_ori_shift)` between `q_goal` and `clamp(q_goal, [lo_eff, hi_eff])`.
  - Float tolerance: `1e-6 rad` (`1e-6 m` position, `1e-6 rad` orientation):
    1. `exceed_linf <= 1e-6 rad` → **`PASS_IN_BOUNDS`** (admitted; evaluate original task).
    2. `1e-6 rad < exceed_linf <= 0.010 + 1e-6 rad` AND `ee_pos_shift <= 0.020 + 1e-6 m` AND `ee_ori_shift <= 0.200 + 1e-6 rad` → **`CLAMP_AND_EVAL`** (admitted; boundary `3.14 vs 3.13` has `exceed_linf = 0.010000000000000231 <= 0.010001` → deterministically `CLAMP_AND_EVAL`).
    3. Otherwise → **`INVALID_GENERATION_EXCLUDE`** (automatically excluded pre-launch, independent of run outcomes; excluded scenes are NOT enrolled or executed).
- **Online Execution Mechanism for `CLAMP_AND_EVAL` Scenes**:
  - The online launcher (`run_phase_c4_4_verified_regime_smoke.sh`) and evaluator (`evaluate_phase_d_run.py`) consume ONLY `(goal_position, goal_orientation, initial_q)` from the immutable frozen `phase_e_obstacle_goal_pool_30.json` (`SHA fbcd2816f594e1970f59e4aae2183f14a9764e623d80b86b2d37cf3a4cad1d45`), NEVER `terminal_best_q`.
  - All 5 arms internally enforce native joint limits `[lo + 0.010, hi - 0.010] rad` via `mpc/joint_position_margin = 0.010`, and arrival is certified when the EE stays within `≤ 20 mm` position and `≤ 0.20 rad` orientation for `0.10 s`.
  - Because `CLAMP_AND_EVAL` guarantees that `q_goal_clamped ∈ [lo_eff, hi_eff]` already maps to an EE pose inside the `20 mm / 0.20 rad` arrival ball of `(goal_position, goal_orientation)`, every `CLAMP_AND_EVAL` scene is provably reachable inside native execution limits with **zero modification** to frozen task pools or frozen binaries. Both `goal_gate_verdict` and `q_goal_eval` are recorded in enrollment metadata and used identically by geometric stratification.
- **Output Artifact**: `STUDY/viscdf_round39/GOALGATE/test_29_screening.json` (generated strictly AFTER Phase A lock; every test scene file read logged in `TESTLOG/test_file_access.jsonl`). Let $N_{\text{valid}} \le 29$ be the admitted scene count (`PASS_IN_BOUNDS + CLAMP_AND_EVAL`).

---

## 3. Objective Geometric Difficulty Stratification (Zero Run Results)

- **Script**: `experiments/viscdf_round39/stratify_test39.py` (SHA locked in §8).
- **Exact Geometric Rule**:
  - Uses the exact frozen collision geometry from `map_resolution.py`: `d1_geometry.so` (SHA `60b445063775c814362dd9b457bd7d5d3ba8367dc7e2d64729cb5680ff3a8541`), `Arm_with_self_filter_collision.urdf` (21 moving-body collision primitives), and the frozen 5 cm occupancy lattice (`38×38×23`, origin `[-0.95, -0.95, 0.0]`, voxel size `0.05 m`, circumradius `r = 0.05 * sqrt(3)/2 ≈ 0.043301 m`, floor `z = 0` included, 22-cell `FIXED_MOUNT` mask ignored).
  - Parses obstacle boxes directly from `scene.world` and evaluates `129` evenly spaced configurations along the direct joint-space segment `q(t) = (1 - t) q_start + t q_goal_eval`, `t ∈ [0, 1]`, where `q_goal_eval = clamp(q_goal, NATIVE_LIMITS)`:
    $$\text{direct\_min\_clearance\_m} = \min_{t \in \{0, \frac{1}{128}, \dots, 1\}} \left(\min_{v \in \mathcal{O}_{5\text{cm}}} d_1(q(t), v) - r\right)$$
  - **Classification**:
    - **`Hard` (`难`)**: `direct_min_clearance_m <= 0.0 m` (direct joint-space path is blocked by an obstacle).
    - **`Easy` (`易`)**: `direct_min_clearance_m > 0.0 m` (direct joint-space path is clear).
  - Also records continuous `direct_min_clearance_m`, `direct_obstacle_lattice_clearance_m`, and `min_box_to_direct_path_m` (2 cm dense box-surface sampling).
- **Development-Set Calibration Receipt** (`STUDY/viscdf_round39/PREREG/stratify_dev_verify.json`, SHA `100c685f75955e63e3e5ce19f93bdcedf3fb4b8bffda3a30ded9af89861a517d`, 0 test reads):
  - **10/10 exact match** on all 10 development scenes:
    - 4 known hard dev scenes `{06, 19, 26, 39}` → all **`Hard`** (`direct_min_clearance_m ∈ [-0.07360, -0.04668] m`; `min_box_to_direct_path_m ∈ [-0.02677, -0.01219] m`).
    - 6 known simple dev scenes `{04, 16, 17, 20, 25, 36}` → all **`Easy`** (`direct_min_clearance_m = +0.10129 m`; `min_box_to_direct_path_m ∈ [+0.35284, +1.32514] m`).
- **Locked Output**: `STUDY/viscdf_round39/PREREG/test_strata_locked.json` (computed strictly pre-launch after `GOALGATE`, zero run results).

---

## 4. Metrics, Hypothesis Tests, Multiplicity Control & Failure Bottleneck Taxonomy

All analyses are executed in a single frozen run of `experiments/viscdf_round39/p5_test_analysis39.py` (SHA locked in §8) after P4 completes, outputting `STUDY/viscdf_round39/P5/test_final_analysis.json`.

### 4.1 Metrics (Main Table: 1 Row per Arm)

1. **Arrival Rate (`reached ∈ {0, 1}` within 60 s into EE tolerance `≤ 20 mm` pos & `≤ 0.20 rad` ori held `0.10 s`)**: overall `arrived / total` AND scene-mean arrival rate with **10,000-replicate scene-cluster bootstrap 95% percentile CI** (`seed = 2026112620`, resampling scenes with replacement to preserve within-scene repeat correlation).
2. **Arrival Time (`arrival_sim_s`)**: median across arrived windows with 10,000-rep scene-cluster bootstrap 95% CI.
3. **Cumulative Wait (`near_static_before_success_s`)**: median across all windows AND across arrived windows, each with 10,000-rep scene-cluster bootstrap 95% CI.
4. **3 s Selected-Sensor Visibility Rate (`selected_sensor_3s` from `D4.json`)**: pooled ratio `seen / observed` with 10,000-rep scene-cluster bootstrap 95% CI.

### 4.2 Prespecified Hypothesis Tests (Analysis Unit = Scene)

For every admitted scene $s \in \{1, \dots, N_{\text{valid}}\}$ with complete 5-arm blocks across its completed repeats ($R_s \in \{1, 2\}$, nominal $R_s = 2$), each arm's scene score is the mean arrival indicator $\bar{y}_{a,s} \in \{0.0, 0.5, 1.0\}$.

- **Sole Primary Test (Unadjusted, $\alpha = 0.05$)**:
  - **`F3a′` vs `F0L` arrival rate**: exact two-sided sign test on paired scene means (ties dropped), accompanied by scene-mean difference + 10,000-rep scene-cluster bootstrap 95% CI, window-level discordant pairs (`a_wins`, `b_wins`, `both_1`, `both_0`, exact sign $p$), and secondary metric paired diffs (joint arrival-time geometric mean ratio `GM(F3a′)/GM(F0L)` + 95% CI, cumulative wait paired diff all & joint + 95% CI, 3 s visibility rate diff + 95% CI).
- **4 Prespecified Secondary Tests (Holm-Bonferroni Family, $m = 4$)**:
  1. `F3a′` vs `Cand-AV-R` (VisCDF viewpoint selection vs uniform random viewpoint selection)
  2. `F3a′` vs `Cand-AV-O3S` (differentiable VisCDF vs raycast O3S viewpoint selection at `K=4`)
  3. `F3a′` vs `Cand-AV-G` (VisCDF gradient guidance vs geometric/legacy frontier guidance)
  4. `Cand-AV-O3S` vs `Cand-AV-R` (raycast O3S vs uniform random viewpoint selection on `F3a′` base)
  - For each secondary contrast: exact two-sided scene-level sign test `p_raw`, **Holm-Bonferroni adjusted `p_holm`**, scene-mean diff + 10,000-rep scene-cluster bootstrap 95% CI, window discordant pairs, plus secondary metric paired diffs (joint arrival-time GM ratio + 95% CI, cumulative wait diff + 95% CI, 3 s visibility rate diff + 95% CI).
- **Stratified Analysis (`Hard` vs `Easy`)**:
  - Per-arm arrival rate (`arrived / total`, scene-mean + 95% CI) and `F3a′` vs `F0L` paired comparison (scene-level sign test + 95% CI + window discordant pairs) reported separately for `Hard` and `Easy` strata locked in `PREREG/test_strata_locked.json`.

### 4.3 Deterministic Per-Arm Failure Bottleneck Proportions

Across all failing windows (`reached == False`) in completed blocks, each failing window is deterministically assigned to exactly one of the 6 R38/P1 categories (`找到但跟不上`, `被拒`, `VisCDF 等看`, `REPAIR`, `超时`, `其他`; counts and percentages summing to `100%` per arm) using priority order verified 4/4 on Round 38 `F3a′` failures (`f3ap_r38_4failures.json`):
1. `超时`: `last_progress_s >= 55.0 s` without terminal exhausted hold (`p2_occ_*_exhausted_hold` / `state_evidence_retry_exhausted_hold`).
2. `VisCDF 等看`: `waiting_visibility_obligation >= 25` or terminal hold referencing visibility/viewpoint.
3. `找到但跟不上`: `p2_occ_nonlinear_recheck_exhausted_hold >= 1` or `p2_occ_lipschitz_exhausted_hold >= 1` or (`NORMAL_s >= 30.0 s` and (`scp_failed >= 1` or `task_uncertified >= 1`)).
4. `被拒`: `total_final_rejections >= 10` and `gcdf_occupied >= 10` and `gcdf_occupied / total_final_rejections >= 0.50` (or `(gcdf_occupied + vbc) / total_final_rejections >= 0.70` with `REPAIR_s < 30.0 s`).
5. `REPAIR`: `REPAIR_s >= 30.0 s` or terminal hold referencing `repair` / `state_evidence` / `hold_q`.
6. `找到但跟不上` (fallback): `NORMAL_s >= 30.0 s` and `first_motion_s is not None`.
7. `其他`: all remaining failing windows (e.g., never moved `first_motion_s is None`).

---

## 5. Execution Order, Block Truncation & Enrollment (`ORDER`)

- **Enrollment Script**: `experiments/viscdf_round39/enroll_test39.py` (SHA locked in §8).
- **Repeat Order**: Execute **all $N_{\text{valid}}$ admitted scenes for Repeat 1 (`TEST_R1`) first**, then **all $N_{\text{valid}}$ admitted scenes for Repeat 2 (`TEST_R2`)**. Within each repeat, scenes are ordered in ascending GEN scene index.
- **Within-Block Randomization**: Within every `(repeat, scene)` 5-arm block, the execution order of `[F3ap, F0L, Cand-AV-R, Cand-AV-O3S, Cand-AV-G]` is uniformly permuted using a single deterministic `random.Random(2026112620)` stream across `TEST_R1` then `TEST_R2`.
- **Total Planned Formal Windows**: $5 \times N_{\text{valid}}$ per repeat ($10 \times N_{\text{valid}} \le 290$ total formal windows, within `FORMAL_LIMIT = 360`).
- **Clean Block-Boundary Truncation**: If disk (`> 92.0 GB` prelaunch) or wall-time requires stopping early, `p4_test_run39.py` stops **only at a complete 5-arm scene-block boundary** (writing `P4/clean_block_truncation.json`), and `p5_test_analysis39.py` automatically restricts all tables and hypothesis tests strictly to **complete 5-arm blocks** (explicitly logging any excluded incomplete block).
- **Order Lock**: `windows/preregistration_TEST_R1.json`, `windows/preregistration_TEST_R2.json`, and `DR/test_order_registration.json` are generated and frozen at `formal = 0` before formal window #1.

---

## 6. Facility-Rerun Rules, Safety Hard Stops & Resource Gates

- **Unarmed Abort (`arm_count == 0`)**: Auto-retry up to **2 times per window** (`attempt = 1 → 2 → 3`), counted as `nonformal` (hard cap `nonformal <= 15`; `9` already used in P2, leaving `6` nonformal slots). Every retry is appended to `STUDY/viscdf_round39/DR/p4_facility_reruns.jsonl`.
- **Armed Window (`arm_count >= 1`)**: Counts strictly as a final result UNLESS launch fails with one of the 3 pre-listed facility faults:
  1. `gazebo_crash` (`gzserver died` / `SIGSEGV` / `SIGABRT` / `gzserver exited`)
  2. `ros_master_drop` (`unable to communicate with master` / `rosmaster died` / `connection refused`)
  3. `disk_gate_false_block` (`disk monitoring stale` / `disk sample does not cover`)
  In those 3 cases only: maximum **1 rerun per window**, logged immediately to `STUDY/viscdf_round39/DR/p4_facility_reruns.jsonl`.
- **Immediate Hard Stops** (write `STUDY/viscdf_round39/SAFETY/stop.json`, halt all launches, wait for user):
  - `contacts > 0`
  - `unknown_min_m < 0.005 m` (`< 5 mm`)
  - `real_object_min_m < 0.005 m` (`< 5 mm`)
  - Any `FREEZE` manifest, binary (5 × 26 = 130 binaries), V1, controller, or protected package (`v8`/`v9`/`v10`) SHA mismatch
  - Disk `project_upper_bytes >= 98.0 GB`
- **Disk Prelaunch Gate & Immediate Per-Window Retention**:
  - Prelaunch gate: `project_upper_bytes + 8 GB <= 100 GB` (`<= 92.0 GB`).
  - Every qualified window immediately runs `window_retention` (preserving core zip under `paper_windows/round39/`, `RESULTS/`, `SAFETY/`, `NOLEAK/`, and deleting heavy raw data and `.runtime_tmp/c642r39*`).

---

## 7. `NOPEEK`, `FREEZE`, `TESTLOG` & `NOLEAK` Enforcement

- **`NOPEEK`**: During P4 (`p4_test_run39.py --repeat 1 / 2`), the runner NEVER reads `reached`, `arrival_sim_s`, `near_static_before_success_s`, or `selected_sensor_3s`, NEVER computes arrival counts/rates/win-loss tallies, and captures child stdout/stderr to per-window log files. Every **10 completed windows** (and at clean completion/truncation), it emits ONE status line containing ONLY safety & facility metrics:
  `[P4_STATUS] rep=R done=N/M contacts=0 min_unk_mm=... min_real_mm=... disk_gb=... backlog_p99_max_ms=... noleak=N/N facility_reruns=...`
- **`FREEZE`**: All 5 arm manifest SHAs, 130 binary SHAs, controller fingerprint, and V1 checkpoint SHA are verified at startup, before every launch, at the end of each repeat, and in P5 final audit.
- **`TESTLOG`**: Every read of any sealed GEN test scene file (`result.json`, `scene.world`) across `goal_limit_gate39.py`, `stratify_test39.py`, `enroll_test39.py`, and `p4_test_run39.py` calls `common39.log_test_access(actor, path, purpose)` appending a Beijing-timestamped + wall-ns + SHA-256 record to `STUDY/viscdf_round39/TESTLOG/test_file_access.jsonl`. P5 proves `first_test_access_wall_ns > prereg_locked_wall_ns` and `test_file_access_count_at_lock == 0`.
- **`NOLEAK`**: Armed planner-only `strace --seccomp-bpf` traces on every test window verify `0` forbidden reads of `.world`/`.sdf`/manifests/lattices across all planning nodes.

---

## 8. Locked Phase A Artifact SHA-256 Manifest

All files below are unit-tested (zero test reads) and committed to git together with this document BEFORE `PREREG/prereg_lock.json` is written:

| Artifact Path (relative to worktree) | SHA-256 (Locked Pre-Test) | Immutable Post-Commit |
|---|---|---|
| `experiments/viscdf_round39/goal_limit_gate39.py` | `4ce1a85b5ab3a6bba6a28eb2b5e397ebfefde224253e8646fa6b443d743c37cb` | **YES (NEVER EDIT)** |
| `experiments/viscdf_round39/stratify_test39.py` | `8da439919fc53c92446e22941bd2c56287c190b3a23c3afee4a6a32aff6dd0c4` | **YES (NEVER EDIT)** |
| `experiments/viscdf_round39/p5_test_analysis39.py` | `79bc0a4c90867dd19d1661beca0131f4d3d32c28f620a5f31290a54fb1079be6` | **YES (NEVER EDIT)** |
| `experiments/viscdf_round39/enroll_test39.py` | `25ba68f0667c5412be1aec9791271a6cb7d7032dffecfe45d82095d592234428` | Locked for P3 |
| `experiments/viscdf_round39/p4_test_run39.py` | `8c7b8f76e7a5e77c4108e5ebf09388f73833723daa1942787292c21ac1f8161b` | Facility-only self-release per §6 if ever needed |
| `experiments/viscdf_round39/common39.py` | `3c328bbcee747531e18867a38750300bf78205303651434f588abc62291350e5` | Locked |
| `experiments/viscdf_round39/namespace39.py` | `e9068e1a6f09bfd9958b3676a7d1bd51b3246dae8e3b7b5c2903732344b33b47` | Locked |
| `experiments/viscdf_round32/harness/round22_runtime.py` | `2f1bed1684d3de3b135dd318fba2bb64f4b6069ef2ef61052d04c1a0513f66c0` | Locked |
