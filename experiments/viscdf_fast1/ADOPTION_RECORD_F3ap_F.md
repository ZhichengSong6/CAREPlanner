# F3a′-F Runtime Adoption Record (`f3ap-fast-runtime`)

- **Date (Beijing Time)**: `2026-12-17`
- **Status**: Adopted as the runtime implementation for comparison experiments (Round 42+) and real-robot experiments.
- **Paper-1 Frozen Data**: Unchanged. All Round 39 formal test results (`paper1-test-final`, `e9c8587`) remain from the frozen original implementation `F3a′` (`22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab`). Paper text states: *"same algorithm, output-equivalent, optimized implementation."*
- **Identity & Fingerprints**:
  - Frozen base manifest SHA256: `22cdd0373ae0cd6319a36777a591186c40921bb5005a4df50182750b6027adab`
  - `F3a′-F` overlay directory: `experiments/viscdf_fast1/f3ap_f_src/` (7 Python files; diff `+1461 / -294`)
  - Overlay SHA256: `504ec6b82272c0f623d20f4f64d86a65ea81283aea607e2c827c1c5913986cd3`
  - Combined fingerprint (`base + overlay`): `e68d7eb371449df95fb198349a1515756446e98f46eb7a99756c377446ea41eb`
  - R1 checkpoint SHA256: `4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002` (unchanged)
  - Execution device: CPU (`OMP=2`, no GPU required; GPU reference was 4.2× slower at `123.09 / 145.03 ms` vs CPU `29.14 / 46.51 ms`).

## 1. Equivalence & Adoption Verification (A1–A3)
- **Offline Equivalence (F2, 368 calls)**:
  - `367/368` (`99.73% ≥ 99%`) final viewpoints satisfy `max|dq| ≤ 1e-6 rad`.
  - Sole difference: `R39_233_p12001e2_c2` (`max|dq| = 1.80e-4 rad`, identical sensor `5`, identical 2 branches, identical pruning `True`), attributed to `fp32_batch_bisection_boundary(min|f|=2.00e-3)` directly on `root_tolerance_f = 0.002`. Unattributed diffs: `0`.
  - Sensor selection agreement: `100.0%`; branch count & order agreement: `100.0%`.
- **A1 Configuration Check**: `0` differences in ROS parameters, environment variables, YAML configs, URDF, C++ binaries, or model weights outside the 6 F1 code optimizations. Commit `d3faf2f` modified only the offline replay script `experiments/viscdf_fast1/fast1_f0_replay.py` to match the frozen online setting (`per_sensor_allow_nominal_proposals=True`).
- **A2 Audit Stream Check**:
  - `selected_*.jsonl`: `367/368` field-exact (`atol ≤ 1e-5`, excl. time/pid/seq; sole diff is `R39_233`); `filter_binding.valid = 364/368` identical on both versions.
  - `filters_*.jsonl`: `754/754` identical count, `753/754` field-exact (`atol ≤ 1e-5`; sole diff `R39_233`).
  - `queries_*.jsonl`: D3 reshape schema passes `14673/14673` (`100%`, `0` errors); row counts differ only because `F3a′-F` evaluates single-head/2-branch batched queries instead of 8-head full queries.
  - D4 multi-cover receipt ambiguity (`71e561d`): confirmed pre-existing in frozen builds (`5` `missing_native_filter_receipt` events, `89` recovered covers, `13` `p3_filter_history37` windows across Round 39's 295 frozen windows, plus Round 37 frozen `F3ab` slot 50), caused by frozen `carry_shared()` clearing receipts on merged obligations.
- **Offline & Loaded Speed**:
  - CPU no-load (368 calls): `p50 = 29.14 ms`, `p95 = 46.51 ms` (6.6× / 6.0× faster than frozen `192.58 / 276.44 ms`; V3 PASS).
  - Loaded replay under live `C0 sc19` (168 calls): `p50 = 165.55 ms`, `p95 = 400.94 ms` (7.1× faster than SPD-4b Group b frozen `1181 / 2486 ms`).

## 2. V4 Online Deviation Record (Post-hoc Threshold Waiver)
- **Online Paired Test (F3, 8 interleaved dev windows, unscored)**:
  - Pooled call wall `p50`: `0.208 s` vs frozen `1.425 s` (6.9× faster; gate `≤ 0.4 s` PASS).
  - Pooled REPAIR still median (4 windows): `0.755 s` vs frozen `3.275 s` (`-76.9%`; gate `≥ 30%` PASS).
  - Safety & arrival (V5): `0` contacts, `min UNKNOWN ≥ 15.73 mm`, `min real object ≥ 17.27 mm`, `4/4` reached (`sc06 2/2`, `sc19 2/2`) vs frozen `3/4` (PASS).
  - **V4 Tail Deviation**: Pooled online call wall `p95 = 1.015 s` (`n = 27` calls across 4 windows), exceeding the `1.0 s` gate by `15 ms` (2/27 calls > 1 s: `sc19 r2` `1.028 s`, `sc06 r2` `1.055 s`).
  - **User Approval (`2026-12-17`)**: User explicitly approved adoption of `F3a′-F` despite the 15 ms `p95` waiver, noting that a `p95` gate over `n = 27` calls captures 1–2 host-load outlier calls and is statistically unstable; online gates should rely on median call time and REPAIR still time while reporting tail latency transparently.

## 3. Rejected Output-Changing Variants (F4)
- **B1 (32-point batch grid + 2 refine)**: `25.05 / 40.62 ms` (only ~4 ms faster than `F3a′-F`), changed `60.87%` (`224/368`) of viewpoints (`max|dq| = 0.0186 rad`), oracle visibility `100.0%`. **NOT ADOPTED**.
- **B2 (1-step projection)**: `24.30 / 34.64 ms`, changed `96.47%` (`355/368`) of viewpoints (`max|dq| = 1.0392 rad`), degraded oracle visibility from `100.0%` to `93.64%` (`93.48%` all-visible calls). **NOT ADOPTED**.
