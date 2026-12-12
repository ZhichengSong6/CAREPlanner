"""Round 36 RTF metric shim: include recorded arm anchor when /clock starts after arm."""
import csv
import importlib.util
from pathlib import Path
import numpy as np

RTF_DEFINITION = dict(
    interval_sim_s=1.0,
    bins=60,
    method=(
        'Fixed1s simulated-time bins from task arm to60s cutoff. Interpolate monotonic wall time '
        'between recorded enclosing /clock pairs. Target60 bins; report observed complete-bin count, '
        'median/minimum and observed-bin aggregate. Never extrapolate an unrecorded final tick.'
    ),
    no_raw_adjacent_tick_minimum=True,
)


def rtf_from_csv(text, clock):
    rows = list(csv.DictReader(text.splitlines()))
    known = {int(r['clock_ns']): int(r['monotonic_ns']) for r in rows}
    for r in clock.get('cutoff_bracket', []):
        known.setdefault(int(r[0]), int(r[1]))
    lo = int(clock['arm_clock_ns'])
    hi = lo + 60_000_000_000
    # Match phase_e_window_clock.py: include the recorded (arm_clock_ns, arm_monotonic_ns) anchor
    # ONLY when clock_pairs.csv does not already bracket arm_clock_ns, preserving bit-for-bit
    # identity on all windows whose /clock subscription began at or before arming.
    if (
        (not known or min(known) > lo)
        and clock.get('arm_clock_ns') is not None
        and clock.get('arm_monotonic_ns') is not None
    ):
        known.setdefault(lo, int(clock['arm_monotonic_ns']))
    pairs = np.asarray(sorted(known.items()), np.int64)
    if len(pairs) < 2 or np.any(np.diff(pairs[:, 0]) <= 0) or np.any(np.diff(pairs[:, 1]) <= 0):
        raise RuntimeError('Clock-pair sequence is not strictly increasing')
    if pairs[0, 0] > lo:
        raise RuntimeError('Clock does not bracket task arm')
    edges = np.arange(61, dtype=np.int64) * 1_000_000_000 + lo
    edges = edges[edges <= pairs[-1, 0]]
    if len(edges) < 2:
        raise RuntimeError('No complete1s RTF bin')
    base_sim = int(pairs[0, 0])
    base_wall = int(pairs[0, 1])
    wall = np.interp(
        (edges - base_sim).astype(float),
        (pairs[:, 0] - base_sim).astype(float),
        (pairs[:, 1] - base_wall).astype(float),
    )
    seconds = np.diff(wall) * 1e-9
    if np.any(seconds <= 0):
        raise RuntimeError('Nonpositive wall-time bin')
    values = 1.0 / seconds
    return dict(
        definition=RTF_DEFINITION,
        median=float(np.median(values)),
        minimum=float(values.min()),
        complete_bins=len(values),
        missing_final_clock_ns=max(0, hi - int(pairs[-1, 0])),
        observed_bin_aggregate=float(len(values) / ((wall[-1] - wall[0]) * 1e-9)),
        per_sim_second=values.tolist(),
        clock_pairs=len(pairs),
        original_reported_overall=clock.get('rtf'),
    )


def retrospective():
    orig_path = Path(__file__).resolve().parent.parent / 'viscdf_round32' / 'host_metrics.py'
    spec = importlib.util.spec_from_file_location('_round32_host_metrics', orig_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.retrospective()
