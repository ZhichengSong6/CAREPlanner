# Round 46 Formal Comparison Preregistration (DRAFT — Sealed Before Collection)

> **Status**: Drafted & sealed in Round 45b (`test_windows_launched = 0`). **No formal test window is launched until explicit user approval.**
> **Scope**: Post-unblinding formal external baseline comparison on the 29 frozen GEN-test scenes (`STUDY/viscdf_round41/P0/test_29_start_goal_frozen.json`, SHA `6b0c8fca1bfbb3b2...`, 15 Hard / 14 Easy, 60 s sim window, clamped `q_goal_eval` per §11). Round 39 P5 outputs remain untouched; Round 44 external arms (`232`w) are retained read-only and marked `"无效：感知管线断连"` under tag `r44-comparison-external-invalid-pipeline`.

## 1. Frozen Runtime Builds & New Sealed Schedule
- **Mainline (contemporaneous rerun)**: `F3a′-F`, tag `f3ap-fast-runtime` (`ee25ab4` -> commit `248902f`, overlay SHA `504ec6b82272c0f6...` on frozen `F3a′` `22cdd037...`).
- **External Baselines**: tag `ext-baselines-paper1-frozen-v2` (fixed R1 `sensor -> map` pipeline matching mainline with 0 node/edge/param diffs, R2 Perception Liveness Gate, unified full-60 s window support):
  - `NBT_2C3A`: Renz NBT (`NBT-1=A, NBT-2=C, NBT-3=A`), newly selected on the 10 GEN-dev scenes in R45b R3 (`7/20` arrived, `9` contact, `0` stuck).
  - `Borelli_2A3A`: Borelli 2024 (`Borelli-1=A, Borelli-2=A, Borelli-3=A`), original selection verified 6/6 identical on dev in R45b R3.
  - `NBT_Contract_1B2C3A`: Renz NBT contract variant (`NBT-1=B, NBT-2=C, NBT-3=A`) — secondary exploratory arm.
  - `Borelli_Contract_1D2A3A`: Borelli 2024 contract variant (`Borelli-1=D, Borelli-2=A, Borelli-3=A`) — secondary exploratory arm.
- **Sealed Schedule**: `STUDY/viscdf_round45/schedules/formal_5arm_290_r46_schedule.json`
  - `5 arms × 29 scenes × 2 repeats = 290` windows, interleaved within each repeat block
  - Fixed seed: `2026121946`
  - Schedule SHA-256: `6fc6799d533e3321e799c39c9d74fe4e28e0b99bd3c43451c83524079d01b61b`
  - Frozen analysis script: `experiments/viscdf_round45/e3_comparison_analysis46.py`
  - Analysis script SHA-256: `b1f619c865ed8dbbf52765b3cc4f3e8443a7d2bad652f76eade886a89d714c17` (verified PASS on R3 dev dry-run).
  - Estimated runtime: `~17.4 h` (`16–19 h`, unified full-60 s across all 5 arms).
  - Estimated disk peak: `91.0 GB <= 92.0 GB` (steady `86.16 -> 87.19 GB` + `3.8 GB` single-window `F3a′-F` scratch; external compact retention keeps `js_trace.npz`, `map_grids.npz`, `contacts.csv`, `confidence_map.log`, `liveness_receipt.json` (~2.5 MB/w) and omits 188 MB raw `contacts.pbstream`).

## 2. Unified 60 s Termination Rule & Primary Endpoint (A1)
- **Unified Full-60 s Window**: All 5 arms run the complete `[arm_clock_ns, arm_clock_ns + 60.0 s]` armed simulation window without early termination on goal arrival or contact (external nodes launched with `--full-window-60s`), eliminating Round 44's termination-rule asymmetry.
- **Primary Endpoint (`success`)**: Round 39 primary definition — exact `evaluate_phase_d_run.py` arrival (`EE pos <= 0.020 m` and `EE ori <= 0.200 rad` vs `FK(q_goal_eval)` held continuously `>= 0.100 s` within `[0, 60.0 s]`), overridden to `success = False` if ANY moving-link Gazebo contact occurs at ANY timestamp in `[0, 60.0 s]`.

## 3. Statistical Tests & Confidence Intervals
- **Primary Contrasts (`m = 2`, α = 0.05)**:
  1. `F3a′-F` vs `NBT_2C3A` (`58` `(scene_index, repeat)` pairs)
  2. `F3a′-F` vs `Borelli_2A3A` (`58` `(scene_index, repeat)` pairs)
- **Primary Test**: Exact two-sided McNemar test on discordant `(scene_index, repeat)` pairs `(a:b)` with Holm-Bonferroni step-down adjustment (`m = 2, alpha = 0.05`).
- **Confidence Intervals**: Exact **Clopper–Pearson 95% binomial CIs** reported for Overall (`x/58`), Hard (`x/30`), and Easy (`x/28`) per arm.
- **Secondary Hypothesis Test**: Exact two-sided **scene-level sign test** (`n = 29` independent scenes; each scene's 2 repeats aggregated to success count in `{0, 1, 2}`, comparing `score_A(s) > score_B(s)` vs `score_B(s) > score_A(s)`), reported with both raw and Holm-adjusted p-values.

## 4. Secondary Descriptive Metrics (A3 & A4 Upgrades)
1. **Contacts, `UNK < 5 mm` window counts, and stuck (`<10%` joint distance reduction on failed windows)**.
2. **5 Live-Map Graded UNKNOWN Metrics** (frozen `window_geometry.so` + 22 `FIXED_MOUNT` mask):
   - Start distance to UNKNOWN (mm, median);
   - Signed min distance to UNKNOWN voxel center (mm, median & worst — note point-to-link SDF saturates geometrically at `-45.00 mm`);
   - Cumulative duration with `d_unk < 5 mm` (s, median & max);
   - First timestamp with `d_unk < 5 mm` (s, median among violating windows);
   - **Live-map `unk_cube_motion_s`** (A4: accumulated motion time `max|dq| >= 0.01 rad/s` where nearest LIVE-map UNKNOWN 5 cm cube at timestamp `t` has `cube_surface_dist == 0`, median & max).
3. **New Unsaturated UNKNOWN-Union SDF Depth (`unk_union_sdf_min_mm`, A3)**: Continuous 3D Euclidean signed distance field over the union of all live `UNKNOWN` voxels `(grid==0) & ~FIXED_MOUNT` evaluated via trilinear interpolation on dense moving-link URDF surface points (`experiments/viscdf_round45/unk_union_sdf.py`, median & worst mm; verified non-saturating down to `-112.54 mm` across 121 R3 dev windows).
4. **Paired Arrival Time**: Jointly-reached `(scene, repeat)` pairs (`F3a′-F - other`), median + 10,000-rep scene-cluster bootstrap 95% CI (seed `2026121946`).
5. **Runtime & RTF**: Armed/total wall-clock `p50/p95 (s)` and pooled mean RTF.
6. **Contract Variants**: `NBT_Contract_1B2C3A` and `Borelli_Contract_1D2A3A` full tables.

## 5. Perception Liveness Gate (R2) & NOPEEK Governance
- **Unified R2 Liveness Gate (ALL 5 arms, written to per-window receipt)**:
  1. Map liveness: within `2.0 s` sim time of arming, `ever_seen > 0` and `FREE` voxel count strictly increases above armed baseline (`1,227` prior cells).
  2. Topic liveness: every controller-subscribed topic has `armed_count > 0` and `max_gap_sim_s < 0.5 s`.
  3. Any window failing the gate is marked infrastructure failure and retried in the same slot up to 2 times; a 3rd failure halts collection for root-cause inspection.
- **NOPEEK**: Runner never aggregates or prints arrival counts/rates during collection; progress reports only `completed/290`, liveness/infra retries, and `disk_v2` GB.
- **Safety Events Non-Stopping**: Contact and `UNKNOWN < 5 mm` are recorded over the full 60 s window and do not halt collection.
