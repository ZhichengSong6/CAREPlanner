# F4R-1 Preregistration Plan: Unlock REPAIR Only, Paired A-B-B-A Evaluation

- **Branch**: `f4m-dev` (worktree `.worktrees/viscdf-f4m-dev`)
- **Preregistered**: 2026-12-22 UTC+08:00 (committed BEFORE launching any E1 window)
- **Frozen invariants (ZERO edits, verified by SHA at end)**:
  - `native_F3ap_scope2.json` (`22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab`)
  - Frozen tags: `f3ap-fast-runtime` (`ee25ab45`), `ext-baselines-paper1-frozen-v2` (`0cd92b37`), `paper1-test-final` (`6fbb9ffd`)
  - Test set untouched; all dev runs labeled "揭盲后探索性 / 演示重跑，不计分"

## 1. E0: F4-R Definition (Arm A) vs Concurrent Frozen F3a′-F (Arm B)

| Component | Arm A (`F4-R`) | Arm B (`F3a′-F` concurrent control) |
|---|---|---|
| C++ binaries | Compiled from frozen `8a78540` + F4-R edits | 100% frozen binaries (`native_F3ap_scope2.json`) |
| REPAIR motion seed | `local_sparse_scp_planner.cpp:4413-4430` (`repair_qvis_motion_seed`) | Frozen `repair_hold` |
| `FRONTIER_STEP_INF` / `ESCALATED` | `0.18` / `0.20` rad | Frozen `0.05` / `0.10` rad |
| `scp/trust_region_initial` / `max` | `0.25` / `0.35` rad | Frozen `0.15` / `0.20` rad |
| REPAIR / PROBE velocity cap | `0.50 rad/s` (`local_planner/repair_velocity_cap=0.50`, `local_planner/probe_velocity_cap=0.50`, `execution/repair_command_velocity_cap=0.50`) | Frozen (`probe_velocity_cap=0.50`, REPAIR uncapped) |
| NORMAL velocity limits | Frozen `2.0 rad/s` (all 7 joints) | Frozen `2.0 rad/s` (all 7 joints) |
| `task_generator/max_plan_duration` | Frozen `5.0 s` (fallback `20.0 s` only if `INVALID_TRAJECTORY` observed, reported explicitly) | Frozen `5.0 s` |
| Smooth replan trigger | Frozen (`lead_time=0.35`, `min_phase=0.08`) — NO S1′ edits, NO Step 1 splice code | Frozen (`lead_time=0.35`, `min_phase=0.08`) |
| Safety contract | VBC `20/10 mm`, GCDF `0 mm`, `h = 5 mm`, accel `[3,3,4,4,6,6,6]` | Identical |
| Simulation config | `SIMCFG-1 = L1E` (CARE `0-15`, gzserver `10-15`, recorders/post `16-19 nice +15`; Sunlogin/Xorg/gnome-shell/pet untouched) | Identical |

## 2. E1: Paired A-B-B-A Design (64 Windows)

- **16 A3 Windows** (from `viscdf_f4m1/final16_ref_manifest.json`, 9 Hard + 7 Easy):
  - `w00` `sc04` (Easy, L4), `w01` `sc16` (Easy, L16), `w02` `sc17` (Easy, L17), `w03` `sc20` (Easy, L20), `w04` `sc25` (Easy, L25),
  - `w05` `sc06` (Hard, L6), `w06` `sc19` (Hard, L19), `w07` `sc26` (Hard, L26), `w08` `sc39` (Hard, L39), `w09` `sc06_B1` (Hard, L1061),
  - `w10` `sc06` (Hard, L6, H1-r1), `w11` `sc19` (Hard, L19, H1-r1), `w12` `sc04` (Easy, L4, H1-r1),
  - `w13` `sc06` (Hard, L6, H1-r2), `w14` `sc19` (Hard, L19, H1-r2), `w15` `sc04` (Easy, L4, H1-r2).
- **Execution Order (Strict Per-Window A-B-B-A, 64 slots = 32 pairs)**:
  - For each window `w_i` (`i = 0..15`):
    - `slot 4i+0`: `w_i`, repeat 1, Arm A (`F4-R`)
    - `slot 4i+1`: `w_i`, repeat 1, Arm B (`F3a′-F`)
    - `slot 4i+2`: `w_i`, repeat 2, Arm B (`F3a′-F`)
    - `slot 4i+3`: `w_i`, repeat 2, Arm A (`F4-R`)
- **Primary Metric**: Same-window, same-repeat paired arrival-time savings `dt = T(F3a′-F) - T(F4-R)` (only pairs where BOTH arms reached goal).
  - Report median paired savings (`s`, `%`), wins/losses (`dt > 0.005 s` vs `dt < -0.005 s`), and exact two-sided binomial sign-test `p` for All / Hard / Easy.
- **Keep Rule**:
  1. `0` contacts across all 64 windows (both arms);
  2. `0` online `h < 5.0 mm` violations (Q0-verified `online_safety_eval.py`);
  3. `arrived(F4-R) >= arrived(F3a′-F) - 1` (out of 32);
  4. Median paired savings (All) `> 0 s`.
- **Secondary Metrics (both arms)**: arrival count `/32`, Hard/Easy total time median, NORMAL/REPAIR moving speed median (`max_j |dq_j|`), REPAIR time fraction (`%`), observation motion episode count & median episode duration (`s`), online `h` min (`mm`), contacts, max joint speed during REPAIR (`rad/s`).
- **Hard Stop & Disk Rules**:
  - ANY contact `> 0` or online `h < 5.0 mm` -> immediate stop, retain all raw data in `protected_evidence/`, NO self-release.
  - Pre-launch LIVE `statvfs()` (`live_df_project_gb() <= 90.5 GB`, NO cached `live.json`) AND verify zero lingering `float_map*.lz4blocks` from prior windows.
  - Budget: `<= 72` dev windows (64 planned + up to 8 retries); infra self-release `<= 3/stage`.

## 3. E2: Side-by-Side Videos & Tag (ONLY if F4-R is kept)

- Select the Hard pair closest to median Hard paired savings and the Easy pair closest to median Easy paired savings.
- Record 4 side-by-side Gazebo + map videos (`F4-R` and `F3a′-F` on each of the 2 selected windows; reruns uncounted toward 72w budget).
- Tag `f4m-dev` HEAD as `f4r-dev-r1` (non-frozen).
