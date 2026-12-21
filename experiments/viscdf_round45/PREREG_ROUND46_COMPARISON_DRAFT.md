# Round 46 Formal Comparison Preregistration (FINALIZED DRAFT — Sealed Before Collection)

> **Status**: Finalized in Round 45c (`test_windows_launched = 0`). **No formal test window is launched until explicit user approval after reviewing R6 videos.**
> **Scope**: Post-unblinding formal external baseline comparison on the 29 frozen GEN-test scenes (`STUDY/viscdf_round41/P0/test_29_start_goal_frozen.json`, SHA `6b0c8fca1bfbb3b2...`, 15 Hard / 14 Easy, 60 s sim window, clamped `q_goal_eval` per §11). Round 39 P5 outputs remain untouched; Round 44 external arms (`232`w) are retained read-only and marked `"无效：感知管线断连"` under tag `r44-comparison-external-invalid-pipeline`.

## 1. Frozen Runtime Builds & Sealed Schedule
- **Mainline (contemporaneous rerun)**: `F3a′-F`, tag `f3ap-fast-runtime` (`ee25ab45` -> commit `248902ff`, overlay SHA `504ec6b82272c0f6...` on frozen `F3a′` `22cdd037...`).
- **External Baselines**: tag `ext-baselines-paper1-frozen-v2` (`0cd92b37` -> commit `9fd09e78`; R1 `sensor -> map` pipeline matching mainline with 0 node/edge/param diffs, R2 Perception Liveness Gate, unified full-60 s window support):
  - `NBT_2C3A`: Renz NBT (`NBT-1=A, NBT-2=C, NBT-3=A`), selected on the 10 GEN-dev scenes in R45b R3 (`7/20` arrived, `9` contact, `0` stuck).
  - `Borelli_2A3A`: Borelli 2024 (`Borelli-1=A, Borelli-2=A, Borelli-3=A`), verified 6/6 identical on dev in R45b R3.
  - `NBT_Contract_1B2C3A`: Renz NBT contract variant (`NBT-1=B, NBT-2=C, NBT-3=A`) — secondary exploratory arm.
  - `Borelli_Contract_1D2A3A`: Borelli 2024 contract variant (`Borelli-1=D, Borelli-2=A, Borelli-3=A`) — secondary exploratory arm.
    - **R8 Selection Rule & Verification**: Among `{2A (0.20/0.20 m), 2B (0.05/0.10 m), 2C (0.02/0.06 m)}` evaluated on the 10 GEN-dev scenes, select the variant with `0/10` center-contract violations (`UNKNOWN < 5 mm`) maximizing arrivals (tie-break: fewer contacts, shorter median arrival), falling back to `2A` if `2B` violates. Measured: `2A` (`0/10` arrived, `0/10` UNK<5mm), `2B` (`5/10` arrived, `0/10` contact, `1/10` UNK<5mm on `sc06 r1` at `−0.49 mm`), `2C` (`6/10` arrived, `4/10` contact, `9/10` UNK<5mm) -> **`Bor-1D+2A+3A` retained unchanged**.
- **Sealed Schedule**: `STUDY/viscdf_round45/schedules/formal_5arm_290_r46_schedule.json`
  - `5 arms × 29 scenes × 2 repeats = 290` windows, interleaved within each repeat block
  - Fixed seed: `2026121946` (unchanged; Borelli contract unchanged)
  - Schedule SHA-256: `6fc6799d533e3321e799c39c9d74fe4e28e0b99bd3c43451c83524079d01b61b`
  - Frozen analysis script: `experiments/viscdf_round45/e3_comparison_analysis46.py`
  - Analysis script SHA-256: `bf56981968099e17df90df55c99163f3df1beaa6b0b0797ce416e8fe1f2f2826` (dry-run PASS on R3 dev data).
  - Estimated runtime: `~17.4 h` (`16–19 h`, unified full-60 s across all 5 arms).

## 2. Unified 60 s Termination Rule & Primary Endpoint (A1)
- **Unified Full-60 s Window**: All 5 arms run the complete `[arm_clock_ns, arm_clock_ns + 60.0 s]` armed simulation window without early termination on goal arrival or contact (external nodes launched with `--full-window-60s`).
- **Primary Endpoint (`success`)**: Round 39 primary definition — exact `evaluate_phase_d_run.py` arrival (`EE pos <= 0.020 m` and `EE ori <= 0.200 rad` vs `FK(q_goal_eval)` held continuously `>= 0.100 s` within `[0, 60.0 s]`), overridden to `success = False` if ANY moving-link Gazebo contact occurs at ANY timestamp in `[0, 60.0 s]`.

## 3. Statistical Tests & Confidence Intervals
- **Primary Contrasts (`m = 2`, α = 0.05)**:
  1. `F3a′-F` vs `NBT_2C3A` (`58` `(scene_index, repeat)` pairs)
  2. `F3a′-F` vs `Borelli_2A3A` (`58` `(scene_index, repeat)` pairs)
- **Primary Test**: Exact two-sided McNemar test on discordant `(scene_index, repeat)` pairs `(a:b)` with Holm-Bonferroni step-down adjustment (`m = 2, alpha = 0.05`).
- **Confidence Intervals**: Exact **Clopper–Pearson 95% binomial CIs** reported for Overall (`x/58`), Hard (`x/30`), and Easy (`x/28`) per arm.
- **Secondary Hypothesis Test**: Exact two-sided **scene-level sign test** (`n = 29` independent scenes; each scene's 2 repeats aggregated to success count in `{0, 1, 2}`), reported with raw and Holm-adjusted p-values.

## 4. Dual-Definition Safety Metrics (R9: Both Center & Geometric Reported)
Every arm reports BOTH safety definitions side-by-side:
1. **Center-Contract Metrics (5 metrics, matching our safety contract `d_center >= 5 mm`)**:
   - Start distance to UNKNOWN voxel center (mm, median);
   - Signed minimum distance to UNKNOWN voxel center (mm, median & worst; note point-to-link SDF saturates geometrically at `−45.00 mm`);
   - Cumulative duration with `d_center < 5 mm` (s, median & max);
   - First timestamp entering `d_center < 5 mm` (s, median among violating windows);
   - Live-map `unk_cube_motion_s` (s, median & max; motion `max|dq| >= 0.01 rad/s` intersecting live UNKNOWN 5 cm cube).
2. **Geometric-Contract Metrics (A3 Unsaturated UNKNOWN-Union SDF, `unk_union_sdf.py`)**:
   - Minimum geometric depth `unk_union_sdf_min_mm` (mm, median & worst) + count of windows with `< 0 mm`;
   - Cumulative penetration duration `unk_union_sdf_lt0_duration_s` (`sdf < 0 mm`, s, median & max);
   - First penetration timestamp `first_unk_union_sdf_lt0_sim_s` (`sdf < 0 mm`, s, median among `< 0` windows).
3. **Additional Descriptive Metrics**: Contact window counts, stuck (`<10%` joint distance reduction on failed windows), paired arrival time difference (10,000-rep scene-cluster bootstrap 95% CI, seed `2026121946`), wall-clock `p50/p95 (s)`, mean RTF, and both contract variants.

## 5. Contact Evidence Retention, Disk Budget & Liveness Governance (R2 & R9)
- **Contact Evidence Extraction & Verification (`experiments/viscdf_round45/r9_contact_evidence_extractor.py`)**:
  - For every contacting window, ALL moving-link Gazebo contact events (timestamp `sim_ns`, link pair `collision1/collision2`, 3D contact position `pos_xyz_m`, penetration depths `depths_m`/`max_depth_m`) are extracted from `contacts.pbstream` into compact `contact_events.jsonl.zst` (~2–25 KB/w).
  - The extractor reloads `contact_events.jsonl.zst` and verifies **100% row-by-row exact parity** against a fresh decode of `contacts.pbstream` BEFORE `contacts.pbstream` may be removed (verified 3/3 PASS on R44 contacting windows, 1,624×–54,839× compression).
  - **Spot-Check Raw Retention**: The **first 10 contacting windows** retain their complete compressed raw `contacts.pbstream` stream for independent audit spot-checking; windows `> 10` remove `contacts.pbstream` only after parity PASS.
- **Disk Peak Composition & `91.5 GB` Pause Gate**:
  - Baseline steady `disk_v2` (post-R45c, incl. R6 videos): `87.02 GB` (or `86.16 GB` prior baseline)
  - `58 × F3a′-F` retained (`core_packet.tar.zst` ~1.2 MB + `physical_distances.npz` ~6.5 MB): `+0.45 GB`
  - `232 × external` compact retained (`js_trace.npz`, `map_grids.npz`, `contacts.csv`, `contact_events.jsonl.zst`, `confidence_map.log`, `liveness_receipt.json`, ~2.5 MB/w): `+0.58 GB`
  - First 10 contacting windows full raw `contacts.pbstream` (zstd ~25 MB/w × 10): `+0.25 GB`
  - Single-window transient scratch (`F3a′-F` `sim_out` + `.runtime_tmp`, cleaned after each window): `+3.80 GB`
  - Steady end estimate: `88.30 GB`; Peak transient estimate: `92.10 GB` (from `87.02 GB` base; `91.24 GB` from `86.16 GB` base).
  - **Mandatory Per-Window Disk Gate**: Check `disk_v2` after EVERY completed window. If `disk_v2 > 91.5 GB`, **pause collection immediately and report to user** (never force past 91.5 GB / 92.0 GB cap).
- **Unified R2 Liveness Gate (ALL 5 arms)**: Within `2.0 s` sim time of arming, `ever_seen > 0` & `FREE` increases; every subscribed topic has `armed_count > 0` & `max_gap_sim_s < 0.5 s`. Max 2 retries per slot then halt.
- **NOPEEK & Non-Stopping Safety Events**: Runner never aggregates/prints arrival counts or rates during collection; contact and `UNKNOWN < 5 mm` are recorded over the full 60 s window without halting.
