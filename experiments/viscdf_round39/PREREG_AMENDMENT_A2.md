# CAREPlanner GEN Sealed Test-Set Preregistration — Amendment A2 (Round 39 P4)

> **STATUS: PREREGISTRATION AMENDMENT A2 — COMMITTED AND LOCKED BEFORE RESUMING P4 AT SLOT 96 / 145**
>
> - **Original Preregistration (Immutable, Untouched)**:
>   - File: `experiments/viscdf_round39/TEST_PREREGISTRATION_FINAL.md`
>   - SHA-256: `81a32f1956e182c9b821f6d35d92088d9ccd85eb6841518066972135bbcddb00`
>   - Commit SHA: `e25c3c5f9a675a75d9a3d57673681c4fd03e6160`
>   - Locked Beijing Time: `2026-12-14 01:39:30 UTC+08:00` (`test_file_access_count_at_lock == 0`)
> - **Amendment A1 (Immutable, Untouched)**:
>   - File: `experiments/viscdf_round39/PREREG_AMENDMENT_A1.md`
>   - SHA-256: `d0bbcfa77ceb7320629cc80586de7f7fcb484e5f8913d7a023020a8c44228d89`
>   - Commit SHA: `12fd18ca157241a1bec9117267ad03544f286cc0`
>   - Locked Beijing Time: `2026-12-14 11:09:33 UTC+08:00`
> - **Untouched Frozen Artifacts**: `TEST_PREREGISTRATION_FINAL.md`, `PREREG_AMENDMENT_A1.md`, `goal_limit_gate39.py` (`4ce1a85b…`), `stratify_test39.py` (`8da43991…`), `p5_test_analysis39.py` (`79bc0a4c…`), `enroll_test39.py` (`25ba68f0…`), all 5 frozen test builds (`F3a′`, `F0L`, `Cand-AV-R`, `Cand-AV-O3S`, `Cand-AV-G`, `5 × 26 = 130` binaries), controller baseline (`eb5c9ab8…`), VisCDF `V1` checkpoint (`4f395926…`), and protected packages `PKG/v8..v10` remain **100% untouched and byte-identical**.
> - **Scope of Amendment A2**: Refines **ONLY Q-class Condition 1** from whole-object to local (`< 5 mm` surface region) voxel-state evaluation, sets Window 95 disposition, records P4 self-release #2 (`DR-R39-P4-SR2`) for the forensics log-parser sanitization, and adds one local-voxel-state column to final report Section 7. All other provisions of Amendment A1 and `TEST_PREREGISTRATION_FINAL.md` remain unchanged (zero hypothesis-test changes; zero `NOPEEK` relaxation).

---

## 1. Triggering Event & Window 95 Disposition

- **Triggering Window**: Window 95 (`c642r39t1cavr27023e1`, Repeat 1, Slot `95 / 145`, Block `19`, Arm `Cand-AV-R`, GEN Scene `27` [`Hard`, `PASS_IN_BOUNDS`]).
- **Observed Safety Measurement**: `real_object_min = 2.7401 mm` (`0.0027401 m`) at `instant_ns = 25580000000` (`t = 25.580 s` sim time, `wrist_link3` vs `generated_box_01/body`), with `0` physical contacts and `unknown_min = 16.296 mm` whole-window (`35.386 mm` at `instant_ns`).
- **Forensic Diagnosis (Read-Only, `NOPEEK`)**:
  - All online safety gates passed (`contacts == 0`, `unknown_min >= 5 mm`, `final_gcdf` safe, `candidate_vbc 20 mm` pass, `execution_vbc 10 mm` pass, `[P2_OCC_METRIC_QP]` `min_vol_m = 22.95 mm`, `nl_ok=1, lip_ok=1`).
  - Controller tracking error at `instant_ns` was `<= 2.0 mm` (clearance shift `0.0259 mm`, worst-link FK error `0.2429 mm`).
  - Whole-object voxel tally for `generated_box_01/body` (`18.6 × 13.8 × 19.0 cm`, `80` intersecting 5 cm voxels) was `50 UNKNOWN / 26 OCCUPIED / 4 FREE`, which failed A1's whole-object Condition 1.
  - Exact surface-patch FCL geometry (`∂B ∩ V_i` against all 24 moving URDF collision bodies) shows that ALL points on the surface of `generated_box_01/body` within `< 5.0 mm` of the arm (including the closest witness point `pt_box = [0.22816, 0.06210, 0.92652]`) fall exclusively in `2` voxels: `cid=21455` (`2.7401 mm`, `UNKNOWN`) and `cid=21454` (`3.1324 mm`, `UNKNOWN`) — i.e., **`2/2 UNKNOWN` (`0 FREE`, `0 OCCUPIED`)**. The nearest `OCCUPIED` and `FREE` voxels on the opposite side of the box are `67.15 mm` and `127.14 mm` from the arm (`35.39 mm` and `>100 mm` along the box surface).
  - Root cause is identical to Window 42: 5 cm `UNKNOWN`-cube quantization (`wrist_link3` maintained `35.39 mm` to the center of `UNKNOWN` voxel `cid=21455`, while the unobserved box corner protruded `34.28 mm` from that voxel's center).
- **Disposition of Window 95**:
  - Window 95 (`c642r39t1cavr27023e1`) **counts as an armed formal result** under its preregistered slot (Slot 95, Block 19, Repeat 1).
  - Window 95 is **NOT rerun**.
  - Window 95 is recorded as **Q-class event #2 / 15**, finalized strictly under `NOPEEK`, and retained under `DR-A1-RET` (full unique raw data preserved in `windows/c642r39t1cavr27023e1/` and `decision_audit/c642r39t1cavr27023e1/`).

---

## 2. Amended Q-Class Condition 1 (Local `< 5 mm` Surface Voxels)

Amendment A2 replaces **ONLY Condition 1** of Amendment A1 §2.1. Conditions 2 (all safety gates passed), 3 (tracking error `<= 2.0 mm`), all unchanged hard stops (`contacts > 0`, `unknown_min < 5 mm`, `FREEZE` mismatch, disk `>= 98 GB`), cumulative Q-class cap (`<= 15`), raw-data retention policy (`DR-A1-RET`), and the 3 post-test descriptive safety metrics remain **100% unchanged**.

### 2.1 New Condition 1 (Local)

At `instant_ns` (the instant of minimum real-object distance), using the causal online map (`<= instant_ns`, `age <= 500 ms`, valid `0/1/2` grid) and exact FCL geometry between all moving robot links and the surface patches `∂B ∩ V_i` of every 5 cm voxel `V_i` intersecting the offending object `B` (excluding `physical_ground`):

- Define the **local close voxel set** `V_close(instant_ns)` as all 5 cm voxels `V_i` containing at least one point on the surface of the offending object `B` at exact FCL distance `< 5.0 mm` from the moving robot arm (and always including the voxel(s) containing the closest witness point(s) on `∂B`, i.e., `d(arm, ∂B ∩ V_i) < 0.005 m` or `d(arm, ∂B ∩ V_i) <= global_min_m + 1e-6 m`).
- **Condition 1 PASS (`Q` eligible)** iff:
  - `map_valid == True` and `object != 'physical_ground'`
  - `|V_close| > 0`
  - **Every voxel in `V_close` is `UNKNOWN`** (`local_unknown == |V_close|`, `local_free == 0`, `local_occupied == 0`).
- **Condition 1 FAIL → `OTHER` + IMMEDIATE HARD STOP**:
  - **Any voxel in `V_close` is `FREE`**: classify as **`OTHER` — 地图规则类 (`map_rule_free`)** and hard stop immediately.
  - **Any voxel in `V_close` is `OCCUPIED`**: classify as **`OTHER` — 守卫失效类 (`guard_failure_occupied`)** and hard stop immediately.
  - Missing/stale/corrupt map, surface patch distance mismatch (`|patch_global_min - actual_min_m| > 1e-4 m`), or empty `V_close`: classify as **`OTHER` (`forensics_inconclusive_or_error`)** and hard stop immediately.

---

## 3. Forensics Script Update & P4 Self-Release #2 (`DR-R39-P4-SR2`)

- **Changes committed together with `PREREG_AMENDMENT_A2.md`**:
  1. `experiments/viscdf_round39/a1_safety_forensics39.py`:
     - 5-line ROS log sanitization in `_scan_p2_occ_metric_qp` stripping interleaved ANSI / ROS log prefixes (e.g., `1\x1b[WARN]`) on `[P2_OCC_METRIC_QP]` lines;
     - Amendment A2 local Condition 1 (`_compute_local_close_voxels` via exact FCL `∂B ∩ V_i` surface patches) with explicit `map_rule_free` and `guard_failure_occupied` `OTHER` subtypes;
     - Expanded `--self-test` covering real Window 42 (`Q`), real Window 95 (`Q`), original 6 negative tests, plus 2 new negative tests (closest point in `FREE` → `OTHER` `map_rule_free`; closest point in `OCCUPIED` → `OTHER` `guard_failure_occupied`).
  2. `experiments/viscdf_round39/p4_test_run39.py`:
     - Add `PREREG_AMENDMENT_A2.md` and `prereg_amendment_a2_lock.json` to `EXTRA_FORBIDDEN_NAMES` (`NOLEAK`);
     - Record `local_close_voxel_states` (`近距点所在格状态`) in `SAFETY/q_class_events.jsonl` and `SAFETY/q_class_receipts/<tag>.json`;
     - Align `check_q_cap` return keys (`allowed`, `next_q_index`) with `record_q_class_event`.
- **Self-Release Accounting**: Counted as **P4 self-release #2 / 3 (`DR-R39-P4-SR2`)** under `PROTOCOL_STANDING.md §6`. Zero edits to planner C++/Python decision code, safety parameters, controller, VisCDF `V1`, or frozen builds. Verified by `--self-test` and dual-directory no-Gazebo `--dry-run`.

---

## 4. Report Section 7 Addition

- Final report Section 7 (`安全`) retains the Round 39 + Amendment A1 format (1 line per Q-class event, max 15 lines) and **adds one column**: **`近距点所在格状态`** (`local_close_voxel_states`, e.g., `1/1 U (0F/0O)` or `2/2 U (0F/0O)`), alongside whole-object voxel states.
