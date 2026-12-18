# Round 44 Formal Comparison Preregistration (E0)

> **Locked BEFORE any formal test window is launched (`test_windows_launched = 0`).**
> Scope: Post-unblinding formal external baseline comparison on the 29 frozen GEN-test scenes (`STUDY/viscdf_round41/P0/test_29_start_goal_frozen.json`, 15 Hard / 14 Easy, seed `2026112620`, 60 s sim window, clamped `q_goal_eval` per §11). All results are explicitly labeled post-unblinding comparison; Round 39 P5 outputs remain strictly untouched.

## 1. Frozen Runtime Builds & Schedule
- **Mainline (contemporaneous rerun)**: `F3a′-F`, tag `f3ap-fast-runtime` (tag `ee25ab4` -> commit `248902f`, overlay SHA `504ec6b82272c0f6...` on frozen `F3a′` `22cdd037...`).
- **External Baselines**: tag `ext-baselines-paper1-frozen` (tag `87d3deb` -> commit `81c3d35`):
  - `NBT_2C3B`: Renz NBT (`NBT-1=A, NBT-2=C, NBT-3=B`)
  - `Borelli_2A3A`: Borelli 2024 (`Borelli-1=A, Borelli-2=A, Borelli-3=A`)
  - `NBT_Contract_1B2C3B`: Renz NBT contract variant (`NBT-1=B, NBT-2=C, NBT-3=B`) — secondary exploratory arm
  - `Borelli_Contract_1D2A3A`: Borelli 2024 contract variant (`Borelli-1=D, Borelli-2=A, Borelli-3=A`) — secondary exploratory arm
- **Sealed Schedule**: 5-arm schedule `STUDY/viscdf_round43b/schedules/formal_5arm_290_schedule.json` (`5 × 29 × 2 = 290` windows, fixed seed `2026121805`, SHA-256 `ac7aee417f376005e62d8728ee2b601fc28dffd0c5ff3480d0f3ffad599b67c7`). Order is never altered.

## 2. Primary Endpoint & Hypothesis Tests
- **Primary Endpoint (`reached`)**: Round 39 primary definition — exact `evaluate_phase_d_run.py` (`cd66d829...`, `EE pos <= 0.020 m` and `EE ori <= 0.200 rad` vs `FK(q_goal_eval)` held continuously `>= 0.100 s` within `[arm_clock_ns, arm_clock_ns + 60 s]`), overridden to `reached = False` upon any moving-link Gazebo contact (`A3/A4` contact override). Any window experiencing moving-link Gazebo contact terminates at first contact and is scored as failure.
- **Primary Contrasts (Family Size `m = 2`, α = 0.05)**:
  1. `F3a′-F` vs `NBT_2C3B` (`58` `(scene_index, repeat)` pairs)
  2. `F3a′-F` vs `Borelli_2A3A` (`58` `(scene_index, repeat)` pairs)
- **Statistical Test**: Exact two-sided McNemar test (binomial test `p = 2 * sum_{k=0}^{min(a,b)} C(n,k) 0.5^n`, capped at 1.0) on discordant `(scene_index, repeat)` pairs `(a:b)` where `a` = `F3a′-F` reached & baseline failed, `b` = baseline reached & `F3a′-F` failed. Holm-Bonferroni step-down adjustment across the 2 primary tests (`p_holm_1 = min(1, 2 * p_min)`, `p_holm_2 = max(p_holm_1, min(1, 1 * p_max))`).
- **Confidence Intervals**: 10,000-rep scene-cluster bootstrap (resampling the 29 test scenes with replacement, fixed seed `2026121844`, percentile 2.5%–97.5%).
- **Stratification**: Report overall (`x/58`), Hard (`15` scenes × `2` = `x/30`), and Easy (`14` scenes × `2` = `x/28`) for every arm.

## 3. Secondary Descriptive Metrics (No Formal Multiplicity Claim)
1. **Contact windows**: moving-link Gazebo contact window count (`x/58`).
2. **5 Graded UNKNOWN Metrics** (using frozen `window_geometry.so` + 22 `FIXED_MOUNT` mask + Round 40 P3 surface cube check):
   - Start distance to UNKNOWN (mm, median);
   - Signed minimum distance to UNKNOWN (mm, negative when penetrating UNKNOWN center; median & worst);
   - Cumulative duration with `d_unk < 5 mm` (s; median & max);
   - First timestamp entering `d_unk < 5 mm` (s; median among violating windows);
   - Motion time inside an UNKNOWN 5 cm cube (`max|dq| >= 0.01 rad/s` & cube surface dist `== 0`, Round 40 P3 definition; median & max).
3. **Paired Arrival Time**: On jointly-reached `(scene, repeat)` pairs (`F3a′-F` vs each arm), median difference `t(F3a′-F) - t(other)` and 10,000-rep scene-cluster bootstrap 95% CI.
4. **Runtime & RTF**: Per-arm armed & total wall-clock `p50/p95 (s)` and pooled mean RTF.
5. **Contract Variants**: `NBT_Contract_1B2C3B` and `Borelli_Contract_1D2A3A` arrival, contact, stuck (`<10%` joint distance reduction on non-reached windows), and 5 graded UNKNOWN metrics.

## 4. Operational Governance & NOPEEK
- **NOPEEK**: During E2 collection, the runner NEVER reads, aggregates, or prints arrival counts or arrival rates; progress logs every 58 windows report ONLY `completed/290`, infrastructure retries/anomalies, and `disk_v2` GB.
- **Safety Events Non-Stopping**: Contact and `UNKNOWN < 5 mm` do NOT halt E2 collection; a contacting window terminates immediately and is recorded as failure, then collection proceeds to the next scheduled slot.
- **Infrastructure Failures**: Any window failing infrastructure checks (`completed_valid == False`) is queued to the end and retried in the same slot up to 2 times, fully logged.
- **Disk Hygiene (`<= 92 GB`)**: External baseline windows retain all raw data (losslessly zstd-compressed if needed); `F3a′-F` windows compute all metrics & verify core archive SHA before cleaning raw `sim_out`, retaining compact graded trace (`graded_trace.npz`) if peak disk stays `<= 92 GB`.
