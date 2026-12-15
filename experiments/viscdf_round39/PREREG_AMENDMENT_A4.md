# CAREPlanner GEN Sealed Test-Set Preregistration — Amendment A4 (Round 39 P4c)

> **STATUS: PREREGISTRATION AMENDMENT A4 — COMMITTED AND LOCKED BEFORE RESUMING P4c AT REPEAT 2 SLOT 119 / 145**
>
> - **Original Preregistration (Immutable, Untouched)**:
>   - File: `experiments/viscdf_round39/TEST_PREREGISTRATION_FINAL.md`
>   - SHA-256: `81a32f1956e182c9b821f6d35d92088d9ccd85eb6841518066972135bbcddb00`
> - **Prior Amendments (Immutable, Untouched)**:
>   - `PREREG_AMENDMENT_A1.md`: `d0bbcfa77ceb7320629cc80586de7f7fcb484e5f8913d7a023020a8c44228d89`
>   - `PREREG_AMENDMENT_A2.md`: `bc3e42d2c823ea138cd9bb52c478b70d0525c0ce3673f2da05261d4accaf3267`
>   - `PREREG_AMENDMENT_A3.md`: `31d76f055352975746026a30abebc97a6186f124bdf921382d6c27e282ef7920`
> - **Untouched Frozen Artifacts**: `TEST_PREREGISTRATION_FINAL.md`, `PREREG_AMENDMENT_A1..A3.md`, `goal_limit_gate39.py` (`4ce1a85b…`), `stratify_test39.py` (`8da43991…`), `p5_test_analysis39.py` (`79bc0a4c…`), `enroll_test39.py` (`25ba68f0…`), all 5 frozen test builds (`F3a′`, `F0L`, `Cand-AV-R`, `Cand-AV-O3S`, `Cand-AV-G`, `5 × 26 = 130` binaries), controller baseline (`eb5c9ab8…`), VisCDF `V1` checkpoint (`4f395926…`), and protected packages `PKG/v8..v10` remain **100% untouched and byte-identical**.
> - **Scope of Amendment A4**: Disposes Repeat 2 Window 118 (`c642r39t2f0l32003e2`) as a safety failure (`reached = False`), introduces the `BRAKE_OVERSHOOT` (刹车过冲) triage category (cumulative cap `<= 3`), resets remaining 27 windows as new stage `P4c` (`0 / 3` self-releases), verifies disk projection for completion of all 58/58 blocks (290/290 formal windows), and defines the standalone P5 outcome-definition patch (`p5_a34_outcome_patch39.py`) leaving frozen `p5_test_analysis39.py` untouched. Strict `NOPEEK` remains 100% intact.

---

## 1. Triggering Event & Repeat 2 Window 118 Disposition

- **Triggering Window**: Repeat 2 Slot `118 / 145` (Block `24 / 29`, `c642r39t2f0l32003e2`, frozen baseline **`F0L`**, GEN Scene `32` [`Easy`, `CLAMP_AND_EVAL`]).
- **Observed Safety Measurement**:
  - External supervisor triggered `online_stop.json` (`reason = d_min_below_h`) at `t = 35.650 s` (`detected = 35.652 s`, `2 ms` latency): `unknown_min = 4.8556 mm < 5.0 mm` (`wrist_link2` vs `UNKNOWN` voxel `cid = 21498`, `ijk = (24, 22, 16)`, stopping at `4.63 mm` at `35.660 s`).
  - `contacts = 0`; `real_object_min = 54.50 mm` (`link1` vs `physical_ground`).
  - Root cause: High-speed (`max|dq| = 1.585 rad/s`) braking overshoot with the brake layer disabled (`PROTOCOL_STANDING.md §2`). The committed trajectory (`seq = 52`, `candidate_vbc 20 mm = pass`) kept the reference trajectory at `ref_unk >= 22.62 mm` (`>= 20 mm`) prior to execution-VBC braking onset (`35.624 s`), while dynamic lag/overshoot reached `20.99 mm` (`act_unk = 8.63 mm` at `35.600 s`), pushing final stopping distance `0.37 mm` past `h = 5.0 mm`.
- **Disposition of Window 118**:
  - Window 118 (`c642r39t2f0l32003e2`) **counts as an armed formal result scored as a safety failure (`reached = False`, `arrival_sim_s = None`)** in Slot 118, Block 24, Repeat 2.
  - Window 118 is **NOT rerun**.
  - Recorded as **Brake-Overshoot event #1 / 3**, full unique raw preserved under `DR-A1-RET`.

---

## 2. New `BRAKE_OVERSHOOT` (刹车过冲) Triage Category

Whenever an armed P4c window records `unknown_min < 5 mm` (`d_min_m < 0.005 m`), `p4_test_run39.py` automatically invokes `experiments/viscdf_round39/a1_safety_forensics39.py --overshoot` (read-only, `NOPEEK`).

An event is classified as **`BRAKE_OVERSHOOT`** — scored as safety failure (`reached = False`) & continue — **if and only if ALL FOUR (4) conditions hold simultaneously**:

1. `unknown_min_m < 0.005 m` (`< 5 mm`);
2. Reference trajectory maintained `>= 20.0 mm` (`>= 0.020 m`) clearance to `UNKNOWN` voxel centers prior to execution-VBC brake onset (`candidate_vbc 20 mm` passed on active commit AND `min_ref_unknown_pre_brake_m >= 0.020 m`);
3. `contacts == 0` (zero Gazebo physical contact frames);
4. `real_object_min_m >= 0.005 m` (`>= 5 mm`).

- **Cumulative Cap (`<= 3`)**: Upon Brake-Overshoot event **`#4`** (`> 3`), HARD STOP immediately and wait for user.
- **Other `unknown_min < 5 mm` causes**: Any violation of Conditions 2–4 (or inconclusive forensics) is classified as **`OTHER`** and triggers an IMMEDIATE HARD STOP.
- **Unchanged A1–A3 Rules**: Q-class (A2 local, cap `<= 15`), Contact `MAP_RULE_FREE` (A3, cap `<= 5`), `FREEZE`, `NOPEEK`, `NOLEAK`, disk `<= 92 GB / 98 GB` remain unchanged.

---

## 3. Stage Reset (`P4c`), Disk Projection, & P5 Outcome Patch

- **Stage `P4c`**: Repeat 2 Slots `119..145` (27 remaining windows) form stage `P4c` with self-release counter reset to **`P4c = 0 / 3`** (historical `P4 = 3/3`, `P4b = 3/3` preserved).
- **Disk Projection**:
  - Disk at Window 118 stop: `85.449 GB`; after retiring redundant `.runtime_tmp/c642r39t2f0l32003e2` (~`1.5 GB`) during Window 118 `DR-A1-RET` finalization: `~84.0 GB` (`~8.0 GB` headroom under `92.0 GB` prelaunch gate).
  - Projected final disk after remaining 27 windows: **`85.8 GB`** (normal `65.6 MB/win` median) to **`88.8 GB`** (observed `176.9 MB/win` mean incl. safety raw), staying safely under `92.0 GB` without additional deletion (if disk ever exceeds `92.0 GB` before a new block, clean block-boundary truncation applies per P3/A3).
- **P5 Analysis Protocol**:
  - Frozen `experiments/viscdf_round39/p5_test_analysis39.py` (`79bc0a4c…`) is **NOT modified** and is executed on all **58 / 58 complete blocks** (`290 / 290` formal windows).
  - A dedicated minimal standalone patch (`experiments/viscdf_round39/p5_a34_outcome_patch39.py`), committed before running P5 with its exact git diff line count reported, enforces solely the A3/A4 outcome rule (any contact or safety-failure window scored as `reached = False`, `arrival_sim_s = None` for primary analysis) and produces the parallel original-definition control run (`reached_ignoring_contacts` / raw geometric arrival) via the same untouched frozen `p5_test_analysis39.py`.
