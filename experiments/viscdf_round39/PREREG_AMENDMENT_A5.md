# Round 39 Preregistration Amendment A5

- **Status**: User-authorized preregistration amendment (pre-resume lock, prior to resuming Repeat 2 Slot 129/145).
- **Timestamp (Beijing)**: 2026-12-15 16:30 UTC+08:00
- **Immutable Original Preregistration**: `experiments/viscdf_round39/TEST_PREREGISTRATION_FINAL.md` (SHA-256 `81a32f1956e182c9b821f6d35d92088d9ccd85eb6841518066972135bbcddb00` — UNMODIFIED).
- **Immutable Prior Amendments**:
  - `PREREG_AMENDMENT_A1.md` (SHA-256 `d0bbcfa77ceb320629cc80586de7f7fcb484e5f8913d7a023020a8c44228d89` — UNMODIFIED)
  - `PREREG_AMENDMENT_A2.md` (SHA-256 `bc3e42d2c823ea138cd9bb52c478b70d0525c0ce3673f2da05261d4accaf3267` — UNMODIFIED)
  - `PREREG_AMENDMENT_A3.md` (SHA-256 `31d76f055352975746026a30abebc97a6186f124bdf921382d6c27e282ef7920` — UNMODIFIED)
  - `PREREG_AMENDMENT_A4.md` (SHA-256 `1972e86847e6517db5e6b0e5d888e821a703f32a63e8d47d077776ac70f5679d` — UNMODIFIED)
- **Frozen Builds & Analysis Script**: All 5 test arms (`F3a'`, `F0L`, `Cand-AV-R`, `Cand-AV-O3S`, `Cand-AV-G`), controller (`eb5c9ab8...`), V1 (`4f395926...`), and `p5_test_analysis39.py` (`79bc0a4c...`) remain strictly untouched and frozen.
- **NOPEEK Compliance**: Enforced throughout Repeat 1 (145/145) and Repeat 2 (127/145 completed, Slot 128 halted in postprocess). Zero performance/arrival metrics have been computed, aggregated, or inspected.

---

## 1. Triggering Event (Repeat 2 Window 128 / 145)

- **Window**: `c642r39t2cavo34021e2` (`Cand-AV-O3S`, Test Scene 34, Repeat 2 Slot 128).
- **Observed Read-Only Safety Forensics**:
  - Gazebo contacts: `0`; `unknown_min = 17.58 mm` (`23.38 mm` at `t = 24.505 s`), well above `h = 5 mm`.
  - A2 Local Condition 1 (`< 5 mm` surface voxels): `4/4 UNKNOWN (0 FREE, 0 OCCUPIED)`.
  - Condition 2 (all safety gates): PASS (`final_gcdf_safe`, `candidate_vbc 20 mm`, `execution_vbc 10 mm`, `P2_OCC_METRIC_QP nl_ok=1, lip_ok=1`).
  - Conservative URDF primitive distance: actual `0.00 mm`, commanded reference already `< 5 mm` (`4.60 mm` at `24.501 s`, `4.36 mm` interpolated at `24.505 s`, `3.78 mm` at trajectory stop `24.522 s`).
  - Actual Gazebo STL mesh distance (`wrist_link3.STL`): `7.15 mm` at `24.505 s`, local window minimum `5.38 mm` (`> 5 mm`).
  - Sole reason for A2 `OTHER` hard stop: deceleration overshoot (`~5.55 mm` FK upper bound / `4.60 mm` clearance shift) exceeded the arbitrary `2.0 mm` tracking threshold in A1/A2 Condition 3.
- **Disposition**: Record `c642r39t2cavo34021e2` as **Q-class near-miss #9/15 (`参考级` / reference-level)**, retaining its original armed outcome (full 60 s window completed, `physical_state_count = 120002`, no rerun).

---

## 2. Revised Safety Triage Rules (Effective Immediately)

### 2.1 Removal of Tracking Error as a Classification Gate
- Tracking error (`<= 2 mm`) is **no longer a classification condition** in:
  - A1/A2 Condition 3 (near-miss `< 5 mm` triage), and
  - A3 pre-50 ms tracking error `<= 2 mm` (contact triage).
- Instead, every safety event records three quantitative tracking fields:
  1. `ref_real_min_mm`: commanded reference distance to offending object (mm);
  2. `actual_real_min_mm`: actual distance to offending object (mm);
  3. `max_tracking_error_mm`: maximum link FK tracking error (mm; alongside `clearance_shift_mm`).
- Every event is tagged with a source label (`source_tag`):
  - **`参考级` (`reference_level`)**: if `ref_real_min_mm < 5.0 mm`;
  - **`跟踪级` (`tracking_level`)**: otherwise (`ref_real_min_mm >= 5.0 mm`).

### 2.2 Record-and-Continue Event Categories
All categories below require: **(a) zero `OCCUPIED` voxels** in the local `< 5 mm` surface patch (or contact voxel set), and **(b) all safety gates passed** (`unknown_min >= 5 mm` except A4 brake-overshoot, `final_gcdf_safe`, `candidate_vbc 20 mm`, `execution_vbc 10 mm`, and `P2_OCC_METRIC_QP nl_ok=1, lip_ok=1` when active).

| Category | Local Voxel State | Contact | Cumulative Cap | Primary Outcome Definition |
|---|---|---|---|---|
| **Q-class near-miss (`Q`)** | All `UNKNOWN` (`0F, 0O`) | No (`0`) | Near-miss `<= 15` | Original record |
| **Q-class contact (`Q_CONTACT`)** | All `UNKNOWN` (`0F, 0O`) | Yes (`> 0`) | Contact `<= 5` | NOT reached (per A3) |
| **FREE near-miss (`FREE_NEAR`)** | Contains `FREE` (`0O`) | No (`0`) | Near-miss `<= 15` | Original record |
| **FREE contact (`MAP_RULE_FREE`)** | Contains `FREE` (`0O`) | Yes (`> 0`) | Contact `<= 5` | NOT reached (per A3, tracking gate removed) |
| **Brake overshoot (`BRAKE_OVERSHOOT`)** | — | No (`0`) | Overshoot `<= 3` | NOT reached (per A4) |

### 2.3 Remaining Hard-Stop Conditions (Unchanged / Strict)
Any of the following immediately halts dispatch and waits for the user:
1. Any `OCCUPIED` voxel in the local `< 5 mm` surface patch or contact voxel set;
2. Any safety gate failure;
3. `unknown_min < 5 mm` not meeting all A4 brake-overshoot criteria;
4. Any build fingerprint or protected-file SHA-256 mismatch;
5. Any unclassifiable / inconclusive forensics event;
6. Any cumulative cap exceeded (`near_miss > 15`, `contact > 5`, or `overshoot > 3`).

---

## 3. Strict Sensitivity Outcome Definition (P5 Patch)
- In addition to the **Original** outcome definition and the **Primary (A3/A4/A5)** definition (contact or brake-overshoot = NOT reached), add a third **Strict Sensitivity** definition to the standalone P5 outcome patch committed prior to running P5:
  - **Strict definition**: ANY safety event window (Q near-miss, FREE near-miss, Q contact, FREE contact, or brake overshoot) is counted as **NOT reached** (`reached = False, arrival_sim_s = None`).
- Frozen `p5_test_analysis39.py` (`79bc0a4c...`) remains unmodified and is executed on all 58 complete blocks under all three definitions.

---

## 4. Authorized Disk Cleanup (Strict Order, SHA-Verified)
1. **Two `.runtime_tmp` duplicates** (`c642r39t2cavr10007e2`, `c642r39t2cavo34021e2`): compare SHA-256 file-by-file against `viscdf_round39/windows/<tag>/` (and `native_original.zip`). Delete ONLY if 100% matched; retain and report any mismatched copy.
2. **Round 38 raw streams** (`viscdf_round38/{paper_windows,decision_audit,windows,contacts}`): delete raw streams while preserving all Round 38 summaries, fingerprints, DRs, reports, and EVERY file referenced by the `F3a'` freeze record (`22cdd037...`). Recompute `PKG/v10` and verify 100% SHA match.
3. **Projection**: compute `current_gb + 17 * max_single_window_gb + 2 * 2.5 GB`. If `> 92.0 GB`, apply preregistered whole-block truncation without halting to ask.
4. Delete nothing else.

---

## 5. Self-Release Counter & Resumption
- Retain existing `P4c` self-release counter (`0/3`, do NOT reset).
- Clear stop files (`SAFETY/stop.json`, `online_stop.json`, `P4/safety_stop.json`) after locking this amendment SHA and completing authorized disk cleanup + dual-directory `--dry-run`.
- Resume Repeat 2 from Slot 129 through Slot 145 (`290/290` formal windows, 58/58 complete blocks).

---

## 6. Final Report Additions (Total `<= 8,000` chars, Verbatim A4+A5 Structure)
- Section 1: report freed GB for each of the two deletions and the SHA-256 comparison result.
- Section 3: add column for **Strict-definition arrival rate**.
- Section 5: include **min real-object distance (STL mesh)** alongside primitive URDF; add **per-arm max tracking error and p95 tracking error** (computed ONLY during P5, never during P4); split near-miss counts into **Q-class** and **FREE** columns.
- Section 6: up to **14 rows** of event details, tagging each event `参考级` or `跟踪级`.
