# CAREPlanner GEN Sealed Test-Set Preregistration — Amendment A1 (Round 39 P4)

> **STATUS: PREREGISTRATION AMENDMENT A1 — COMMITTED AND LOCKED BEFORE RESUMING P4 AT SLOT 43 / 145**
>
> - **Original Preregistration (Immutable, Untouched)**:
>   - File: `experiments/viscdf_round39/TEST_PREREGISTRATION_FINAL.md`
>   - SHA-256: `81a32f1956e182c9b821f6d35d92088d9ccd85eb6841518066972135bbcddb00`
>   - Commit SHA: `e25c3c5f9a675a75d9a3d57673681c4fd03e6160`
>   - Locked Beijing Time: `2026-12-14 01:39:30 UTC+08:00` (`test_file_access_count_at_lock == 0`)
> - **Untouched Frozen Artifacts**: `TEST_PREREGISTRATION_FINAL.md`, `goal_limit_gate39.py` (`4ce1a85b…`), `stratify_test39.py` (`8da43991…`), `p5_test_analysis39.py` (`79bc0a4c…`), `enroll_test39.py` (`25ba68f0…`), all 5 frozen test builds (`F3a′`, `F0L`, `Cand-AV-R`, `Cand-AV-O3S`, `Cand-AV-G`, `5 × 26 = 130` binaries), controller baseline (`eb5c9ab8…`), VisCDF `V1` checkpoint (`4f395926…`), and protected packages `PKG/v8..v10` remain **100% untouched and byte-identical**.
> - **Scope of Amendment A1**: Operational safety-forensics triage for `real_object_min < 5 mm` events during P4 execution, Window 42 disposition, cumulative Q-class cap, and 3 additional post-test descriptive safety metrics (zero hypothesis-test changes; zero `NOPEEK` relaxation).

---

## 1. Triggering Event & Window 42 Disposition

- **Triggering Window**: Window 42 (`c642r39t1cavr10007e1`, Repeat 1, Slot `42 / 145`, Block `9`, Arm `Cand-AV-R`, GEN Scene `10` [`Hard`, `CLAMP_AND_EVAL`]).
- **Observed Safety Measurement**: `real_object_min = 0.968 mm` (`0.0009682 m`) at `instant_ns = 30348000000` (`t = 30.348 s` sim time, `wrist_link3` vs `generated_box_00/body`), with `0` physical contacts and `unknown_min >= 5 mm`.
- **Forensic Diagnosis (Read-Only, `NOPEEK`)**:
  - All `36 / 36` 5 cm voxels intersecting `generated_box_00/body` were `UNKNOWN` (`0 OCCUPIED`, `0 FREE`) in the causal online map at `instant_ns`.
  - All online safety gates passed (`contacts == 0`, `unknown_min >= 5 mm`, `final_gcdf` safe, `candidate_vbc 20 mm` pass, `execution_vbc 10 mm` pass, `[P2_OCC_METRIC_QP]` `nl_ok=1, lip_ok=1`).
  - Controller tracking error at `instant_ns` was `<= 2.0 mm` (commanded reference clearance `1.505 mm` vs actual `0.968 mm`, clearance shift = `0.537 mm <= 2.0 mm`; worst-link workspace FK error = `0.796 mm <= 2.0 mm`).
  - Root cause: 5 cm voxel-center vs voxel-cube quantization geometry (a link can maintain `>= 5 mm` to every `UNKNOWN` voxel center while entering the corner of an unobserved 5 cm voxel cube containing an unmeasured box surface).
- **Disposition of Window 42**:
  - Window 42 (`c642r39t1cavr10007e1`) **counts as an armed formal result** under its preregistered slot (Slot 42, Block 9, Repeat 1).
  - Window 42 is **NOT rerun**.
  - Window 42 is recorded as **Q-class event #1 / 15**, finalized strictly under `NOPEEK`, and its raw data is preserved per `PROTOCOL_STANDING.md §8` (see §5 retention DR below).

---

## 2. Automatic Read-Only `NOPEEK` Safety Forensics (`real_object_min < 5 mm`)

Whenever a completed P4 window satisfies `contacts == 0` and `unknown_min_m >= 0.005 m` (`>= 5 mm`) while `real_object_min_m < 0.005 m` (`< 5 mm`), `p4_test_run39.py` automatically invokes `experiments/viscdf_round39/a1_safety_forensics39.py` BEFORE any raw-data retirement. The forensics script is strictly **read-only** and **`NOPEEK`** (it never reads `RESULTS/*.json`, `reached`, `arrival_sim_s`, `min_goal_distance_cm`, or any arrival/performance metric) and logs every `.world` read to `STUDY/viscdf_round39/TESTLOG/test_file_access.jsonl`.

### 2.1 Classification Rule (`Q-class` vs `Other`)

A `real_object_min < 5 mm` event is classified as **`Q` (Q-class / 立方体量化)** — record & continue — **if and only if ALL THREE (3) conditions hold simultaneously**:

1. **All-UNKNOWN Object Voxels at `instant_ns`**:
   - At `instant_ns` (from `SAFETY/<tag>.json`), ALL 5 cm map voxels intersecting the offending real object (`object`, excluding `physical_ground`) are `UNKNOWN` in the causal online map (`<= instant_ns`):
     - `total_voxels > 0`
     - `unknown_voxels == total_voxels`
     - `occupied_voxels == 0`
     - `free_voxels == 0`.
2. **All Safety Gates Passed**:
   - `contacts == 0` (full armed 60 s window)
   - `unknown_min_m >= 0.005 m` (`>= 5 mm`, full armed window and at `instant_ns`)
   - Active committed trajectory covering `instant_ns` passed:
     - `final_gcdf` safe (admitted to VBC with zero GCDF risk/rejection for that commit)
     - `candidate_vbc 20 mm` pass (`success=1`, `has_violation=0`, `violation_count=0`)
     - `execution_vbc 10 mm` pass (`success=1`, `has_violation=0`, zero stop requests covering `[execution_stamp_ns, instant_ns]`)
     - `[P2_OCC_METRIC_QP]` `nl_ok=1, lip_ok=1` on the active commit's converged solve when P2 is active (`CARE_P2_OCCUPIED_METRIC_QP == 'true'`).
3. **Controller Tracking Error `<= 2.0 mm` at `instant_ns`**:
   - Commanded `low_level_reference_state` (`<= instant_ns`, age `<= 50 ms`) vs actual physical state at `instant_ns` satisfies BOTH:
     - Clearance shift: `max(0.0, cmd_ref_real_min_m - actual_real_min_m) <= 0.002 m` (`<= 2.0 mm`)
     - Worst-link workspace FK error (upper bound across all 7 moving links `link1..wrist_link3`): `worst_link_fk_error_m <= 0.002 m` (`<= 2.0 mm`).

Otherwise — if ANY intersecting voxel is `FREE` or `OCCUPIED`, ANY safety gate failed, tracking error `> 2.0 mm`, or forensics is missing/corrupt/inconclusive — the event is classified as **`OTHER` (其他)** and triggers an **IMMEDIATE HARD STOP** (`SAFETY/stop.json` + `P4/safety_stop.json` latched, full raw data preserved, halt all launches and wait for user).

---

## 3. Unchanged Hard Stops & Cumulative Q-Class Cap

- **Unchanged Immediate Hard Stops** (halt immediately, preserve full raw data, wait for user):
  - `contacts > 0`
  - `unknown_min_m < 0.005 m` (`< 5 mm`)
  - Any `FREEZE` manifest, binary (`5 × 26 = 130` binaries), controller, V1 checkpoint, preregistration, or protected package (`v8`/`v9`/`v10`) SHA mismatch
  - Disk `project_upper_bytes >= 98.0 GB` (with clean block-boundary truncation at `> 92.0 GB`)
- **Cumulative Q-Class Cap (`<= 15` Events)**:
  - Every verified Q-class event is appended to `STUDY/viscdf_round39/SAFETY/q_class_events.jsonl` with a detailed receipt at `STUDY/viscdf_round39/SAFETY/q_class_receipts/<tag>.json`, and the running count `q_events=<N>` is printed on every `[P4_STATUS]` line (still strict `NOPEEK`).
  - If cumulative Q-class events exceed `15` (i.e., upon event `#16`), `p4_test_run39.py` **HARD STOPS immediately** (`SAFETY/stop.json` + `P4/safety_stop.json`) and waits for the user.

---

## 4. Three New Post-Test Descriptive Safety Metrics (No Hypothesis Tests)

After all P4 runs complete, in addition to the frozen one-shot run of untouched `experiments/viscdf_round39/p5_test_analysis39.py` (`79bc0a4c…`), a companion post-test script (`experiments/viscdf_round39/p5_amendment_a1_safety39.py`, descriptive only, **no hypothesis tests**) computes and reports 3 additional per-arm descriptive safety metrics across completed blocks:

1. **Per-arm count of windows with `real_object_min < 5 mm`** (and Q-class breakdown).
2. **Per-arm minimum real-object distance (`mm`)** (with window tag, scene, link, and object).
3. **Per-arm maximum penetration depth into any `UNKNOWN` 5 cm voxel cube (`mm`)** (computed from the retained 1 ms physical safety streams / core packages against the causal online map, reporting both the exact cube-face penetration upper bound `max(0, 25.0 - 1000.0 * unknown_min_m / sqrt(3))` and exact axis-aligned 5 cm `UNKNOWN` cube penetration depth `mm`).

### Report Section 7 Requirement

- Final report Section 7 (`安全`) MUST include **1 line per Q-class event** (at most `15` lines total), listing:
  - Window tag / slot, arm, scene, minimum real-object distance (`mm`), and intersecting object voxel states (`U/F/O`).

---

## 5. Q-Class Raw-Data Retention Policy (DR-A1-RET)

- **For `OTHER` / Hard-Stop Windows**: 100% of raw data (`windows/<tag>/` AND `.runtime_tmp/<tag>/`) is preserved untouched.
- **For Verified `Q-class` Windows (Continuing under A1)**:
  - Per `PROTOCOL_STANDING.md §8` ("安全事件窗保留完整原始数据") and the `<= 92.0 GB` prelaunch disk budget:
    - All unique raw data is preserved losslessly:
      1. Verified core paper package (`paper_windows/round39/<tag>.zip`, exact replay verified)
      2. Complete `STUDY/viscdf_round39/windows/<tag>/` (`native_original.zip` containing SHA-verified full `geometry_observations.bag` + all native CSVs, `float_map.lz4blocks`, `float_map.clouds.lz4blocks`, `float_map.*.jsonl`, `sensor_write_audit/`, `command_audit/`, `physics.bin`, `physical_distances.npz`, `file_opens/`)
      3. Complete `STUDY/viscdf_round39/decision_audit/<tag>/` (including `q_class_planner_logs.zip` archiving `controlled.log` & ROS logs, `a1_forensics.json`, `q_class_map_snapshot.npz`, `no_leak.json`, `file_open_traces.zip`, `p4_telemetry_audit.json`, `round39_retained_audit.json`)
      4. `STUDY/viscdf_round39/SAFETY/<tag>.json` and `STUDY/viscdf_round39/SAFETY/q_class_receipts/<tag>.json`.
    - Only the redundant `.runtime_tmp/<tag>/` working copy (~`1.6 GB` of duplicate uncompressed `run/` bag/CSVs already inside SHA-verified `windows/<tag>/native_original.zip` plus temporary build/symlink copies) is removed after `native_original.zip` SHA verification and `q_class_planner_logs.zip` archiving. Zero unique raw bytes are lost; per-Q-class footprint is reduced from `~3.7 GB` to `~2.1 GB`.
