# CAREPlanner GEN Sealed Test-Set Preregistration — Amendment A3 (Round 39 P4b)

> **STATUS: PREREGISTRATION AMENDMENT A3 — COMMITTED AND LOCKED BEFORE RESUMING P4b AT SLOT 129 / 145**
>
> - **Original Preregistration (Immutable, Untouched)**:
>   - File: `experiments/viscdf_round39/TEST_PREREGISTRATION_FINAL.md`
>   - SHA-256: `81a32f1956e182c9b821f6d35d92088d9ccd85eb6841518066972135bbcddb00`
>   - Commit SHA: `e25c3c5f9a675a75d9a3d57673681c4fd03e6160`
>   - Locked Beijing Time: `2026-12-14 01:39:30 UTC+08:00` (`test_file_access_count_at_lock == 0`)
> - **Amendment A1 (Immutable, Untouched)**:
>   - File: `experiments/viscdf_round39/PREREG_AMENDMENT_A1.md`
>   - SHA-256: `d0bbcfa77ceb7320629cc80586de7f7fcb484e5f8913d7a023020a8c44228d89`
> - **Amendment A2 (Immutable, Untouched)**:
>   - File: `experiments/viscdf_round39/PREREG_AMENDMENT_A2.md`
>   - SHA-256: `bc3e42d2c823ea138cd9bb52c478b70d0525c0ce3673f2da05261d4accaf3267`
> - **Untouched Frozen Artifacts**: `TEST_PREREGISTRATION_FINAL.md`, `PREREG_AMENDMENT_A1.md`, `PREREG_AMENDMENT_A2.md`, `goal_limit_gate39.py` (`4ce1a85b…`), `stratify_test39.py` (`8da43991…`), `p5_test_analysis39.py` (`79bc0a4c…`), `enroll_test39.py` (`25ba68f0…`), all 5 frozen test builds (`F3a′`, `F0L`, `Cand-AV-R`, `Cand-AV-O3S`, `Cand-AV-G`, `5 × 26 = 130` binaries), controller baseline (`eb5c9ab8…`), VisCDF `V1` checkpoint (`4f395926…`), and protected packages `PKG/v8..v10` remain **100% untouched and byte-identical**.
> - **Scope of Amendment A3**: Defines contact-window outcome scoring (`reached = False` on any Gazebo contact, plus ignoring-contacts control readout) strictly BEFORE any result statistics (`NOPEEK` intact), sets Window 128 disposition, establishes automatic read-only `NOPEEK` contact triage (`map_rule_free` vs `OTHER`, cumulative contact cap `<= 5`), adds 3 descriptive safety metrics, resets stage self-release counter for `P4b` (`0 / 3`), and records the Round 36–37 raw-stream disk cleanup (`82.009 → 61.228 GB`, `-20.781 GB`, `PKG/v10` 120/120 verified).

---

## 1. Revised Outcome Definition (Locked Before Any Result Statistics; Strict `NOPEEK`)

- **Primary Endpoint (`reached`)**: Any armed test window with Gazebo physical contact (`moving_contact_frames > 0` / `contacts > 0`) MUST be scored as **not reached (`reached = False`, `arrival_sim_s = None`, `failure = '物理接触失败(map_rule_free)'`)** in `RESULTS/<tag>.json`. Because frozen `p5_test_analysis39.py` (`79bc0a4c…`) reads `reached` and `arrival_sim_s` directly, all primary and secondary hypothesis tests automatically treat every contact window as a failure without modifying a single byte of `p5_test_analysis39.py`.
- **Control Readout (`reached_ignoring_contacts`)**: Every `RESULTS/<tag>.json` retains `reached_ignoring_contacts` (the raw geometric goal-arrival boolean before contact override) and `arrival_sim_s_ignoring_contacts`. Post-test companion analysis (`p5_amendment_a3_safety39.py`) reports the "到达（不计接触）" sensitivity table alongside the primary table.

---

## 2. Triggering Event & Window 128 Disposition

- **Triggering Window**: Window 128 (`c642r39t1f3ap34021e1`, Repeat 1, Slot `128 / 145`, Block `26`, Arm `F3a′`, GEN Scene `34` [`Hard`, `PASS_IN_BOUNDS`]).
- **Observed Contact**: `5,966` Gazebo contact frames (`t = 40.326 s .. 58.966 s`, duration `18.640 s`, `care_arm::wrist_link3::wrist_link3_collision` ↔ `generated_box_00::body::collision`).
- **Forensic Diagnosis (Read-Only, `NOPEEK`)**:
  - At `first_c_ns = 40326000000` (`40.326 s`), the closest object-side voxel is `cid = 21430` (`ijk = (24, 19, 17)`), state = **`FREE`** (from `arm + 1 s` v407 continuously through planning `39.902 s`, VBC signoff `39.929 s`, and contact `40.326 s`; NOT in the 1,227-cell startup prior — carved `FREE` by ToF rays passing beneath the suspended box).
  - The bottom face of `generated_box_00/body` (`z_min = 0.8612 m`) protrudes **`13.75 mm`** into the top of `FREE` voxel `cid = 21430` (`z ∈ [0.825, 0.875]`, footprint `35.74 × 44.53 mm`).
  - All online safety gates passed: `unknown_min = 27.00 mm` whole-window / `27.15 mm` at `first_c_ns` (`>= 5 mm`), `final_gcdf = safe`, `candidate_vbc 20 mm = pass`, `execution_vbc 10 mm = pass` (`0/17` violations), `[P2_OCC_METRIC_QP]` `nl_ok=1, lip_ok=1`.
  - Pre-contact 50 ms tracking (`[40.276 s, 40.326 s]`, time-interpolated `low_level_reference_state`): `max_pre50ms_clearance_shift = 0.000 mm <= 2.0 mm`, `cmd_ref_real_min_at_contact = 0.000 mm <= 2.0 mm`, interpolated FK error at contact onset = `1.233 mm <= 2.0 mm` (proving the commanded reference trajectory itself drove into the `FREE` voxel's protruding box bottom, not controller overshoot).
- **Disposition of Window 128**:
  - Window 128 (`c642r39t1f3ap34021e1`) **counts as an armed formal result scored as contact failure (`reached = False`)** in Slot 128, Block 26, Repeat 1.
  - Window 128 is **NOT rerun**.
  - Recorded as **Contact event #1 / 5 (`map_rule_free`)**, full unique raw data preserved under `DR-A1-RET` (including `contacts/c642r39t1f3ap34021e1/`, `windows/c642r39t1f3ap34021e1/`, `decision_audit/c642r39t1f3ap34021e1/`).

---

## 3. Automatic Read-Only `NOPEEK` Contact Triage (`contacts > 0`)

Whenever an armed P4b window records `contacts > 0` (`contact_frames > 0`), `p4_test_run39.py` automatically invokes `experiments/viscdf_round39/a1_safety_forensics39.py --contact` (strictly read-only, `NOPEEK`, `.world` read logged to `TESTLOG`) BEFORE any raw-data retirement.

### 3.1 Classification Rule (`MAP_RULE_FREE` vs `OTHER`)

A contact window is classified as **`MAP_RULE_FREE`** — record as contact failure (`reached = False`) & continue — **if and only if ALL THREE (3) conditions hold simultaneously**:

1. **`FREE` Contact Voxel on Object Side at `first_c_ns`**:
   - At `first_c_ns` (first armed physics contact frame), using the causal online map (`<= first_c_ns`, `age <= 500 ms`, valid `0/1/2` grid) and exact FCL surface patches `∂B ∩ V_i` against the offending object `B` (excluding `physical_ground`), the closest object-side voxel(s) (`closest_voxel_states`) are **`FREE`** (`all(s == 'FREE')`, `closest_cids` non-empty) and the object geometrically protrudes into that `FREE` 5 cm voxel (`protrusion_depth_mm > 0`).
2. **All Online Safety Gates Passed**:
   - `unknown_min_m >= 0.005 m` (`>= 5 mm`, whole-window and at `first_c_ns`);
   - Active committed trajectory covering `first_c_ns` passed `final_gcdf` safe, `candidate_vbc 20 mm` pass (on committed `audited_trajectory_stamp_ns`), `execution_vbc 10 mm` pass, and `[P2_OCC_METRIC_QP]` `nl_ok=1, lip_ok=1` when P2 active.
3. **Pre-Contact 50 ms Tracking Error `<= 2.0 mm`**:
   - Over the 50 ms pre-contact window `[first_c_ns - 50 ms, first_c_ns]` (sampled at 5 ms intervals using linearly time-interpolated `low_level_reference_state`):
     - `max_pre50ms_clearance_shift_m = max_t max(0, cmd_ref_real_min(t) - actual_real_min(t)) <= 0.002 m` (`<= 2.0 mm`), AND
     - `cmd_ref_real_min_at_contact_m <= 0.002 m` (`<= 2.0 mm`), confirming controller tracking overshoot did not reduce clearance into contact.

Otherwise — if the contact voxel is `OCCUPIED` or `UNKNOWN`, ANY online safety gate failed, pre-contact tracking error `> 2.0 mm`, or forensics is missing/corrupt/inconclusive — the event is classified as **`OTHER`** and triggers an **IMMEDIATE HARD STOP** (`contact_stop.json` + `SAFETY/stop.json` + `P4/safety_stop.json`, full raw data preserved, halt all launches and wait for user).

### 3.2 Cumulative Caps & Q-Class Continuation

- **Contact Window Cap (`<= 5`)**: Every verified `MAP_RULE_FREE` contact window is appended to `STUDY/viscdf_round39/SAFETY/contact_events.jsonl` with a receipt at `STUDY/viscdf_round39/SAFETY/contact_receipts/<tag>.json`. If cumulative contact windows exceed **`5`** (i.e., upon contact window **`#6`**), `p4_test_run39.py` **HARD STOPS immediately** and waits for the user.
- **Q-Class Rules**: Continue **Amendment A2** unchanged; cumulative Q-class cap remains **`15`**.
- **Unchanged Hard Stops**: `unknown_min < 5 mm`, any `FREEZE` or protected-package SHA mismatch, disk `>= 98.0 GB`.

---

## 4. Additional Post-Test Descriptive Safety Metrics (No Hypothesis Tests)

Computed after all P4b runs complete (alongside the 3 A1 metrics, zero hypothesis tests):

1. **Per-arm contact window count and contact duration (`s`)** (total and per-event breakdown).
2. **Dual-geometry clearance on near-miss (`< 5 mm`) events**: BOTH conservative primitive-URDF distance (`mm`, `Arm_with_self_filter_collision.urdf`) AND exact Gazebo STL mesh distance (`mm`, `Arm.urdf`).
3. **Test-scene `FREE`-box-overlap statistics**: count of 5 cm voxels intersecting a real box yet marked `FREE` during each test window, plus geometric box protrusion depth (`mm`) into those `FREE` voxels.

### Report Section 7 Requirement

- Final report Section 7 (`安全`) is split into **two tables**:
  1. **Q-class events** (1 row per event, max 15 rows, including `近距点所在格状态`, primitive-URDF distance, and STL mesh distance);
  2. **Contact events** (1 row per event, max 5 rows: window tag/slot, arm, scene, contact duration `s`, root-cause category, and `FREE`-voxel protrusion depth `mm`).

---

## 5. Stage Reset (`P4b`) & Disk Cleanup Audit

- **New Stage `P4b`**: Starting at Slot 129 (`TEST_R1` slots `129..145` + `TEST_R2` slots `1..145`), self-release counter is reset to **`P4b = 0 / 3`** (historical `P4 = 3 / 3` preserved).
- **Disk Audit & Cleanup (`DK/r39_a3_cleanup_receipt.json`)**:
  - Observed Round 39 net growth: normal retired median `65.6 MB/win`; overall test rate incl. safety/near-safety raw retention (excl. one-time EtP qual) `176.9 MB/win`.
  - Pre-cleanup disk at Slot 128: `82.009 GB` (projected `92.6–110.7 GB` for remaining 162 windows, exceeding `92.0 GB` prelaunch gate).
  - Deleted per A3 §3 + §8 (after whitelist & SHA check): Round 36–37 raw streams (`paper_windows/`, `decision_audit/`, `windows/`, `contacts/` — retaining all summaries, fingerprints, DR, reports, and `PKG/v10`), failed nonformal Round 39 EtP qual raw dirs, and SHA-verified redundant `.runtime_tmp/c642r39t1cavo24026e1`.
  - Post-cleanup disk: **`61.228 GB` (`-20.781 GB` freed)**; `PKG/v10` one-click replay verified **120/120 SHA exact match**; `v8`/`v9`/`v10` & all 5 frozen test builds (`130/130` binaries) verified.
  - Updated projection for remaining 162 windows: **`71.9 GB`** (normal rate) to **`89.9 GB`** (observed rate), staying under the `92.0 GB` prelaunch gate (clean block-boundary truncation remains armed if `> 92.0 GB` is reached before any new 5-arm block).
