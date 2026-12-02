"""Fixed-path TOPP reachability and frozen-policy preflight, entirely offline."""
import argparse
import math
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from round16_evidence import X, metric, maps
from round17_protocol import stage, enabled, sha
from run_round8_regression import save


def eliminate_next(rows, next_upper, current_upper):
    """Project A*x+B*y<=c, x>=0, 0<=y<=next_upper onto x.

    Fourier-Motzkin is exact for this two-variable discrete reachability LP.
    It avoids an optimizer call at every path lattice node.
    """
    rows = list(rows) + [(0., -1., 0.), (0., 1., next_upper)]
    low, high, direct = [], [], []
    for a, b, c in rows:
        if abs(b) < 1e-14:
            direct.append((a, c))
        elif b > 0:
            high.append((-a / b, c / b))
        else:
            low.append((-a / b, c / b))
    for al, cl in low:
        for ah, ch in high:
            direct.append((al - ah, ch - cl))
    lo, hi = 0., current_upper
    for a, c in direct:
        if abs(a) < 1e-14:
            if c < -1e-10:
                raise ValueError('empty_reachable_set')
        elif a > 0:
            hi = min(hi, c / a)
        else:
            lo = max(lo, c / a)
    if hi < lo - 1e-9:
        raise ValueError('empty_reachable_set')
    return max(0., hi)


def parameterize(s, tangent, curvature, path_speed_cap, acceleration):
    """Time-optimal on a discretized squared-speed lattice, rest to rest.

    Joint acceleration is q''*sdot²+q'*sddot; both ends of every cell are
    constrained. This is a grid approximation, not a continuous optimality proof.
    """
    s = np.asarray(s); dq = np.asarray(tangent); ddq = np.asarray(curvature)
    caps = np.asarray(path_speed_cap) ** 2
    acceleration = np.broadcast_to(acceleration, (dq.shape[1],))
    if np.any(np.diff(s) <= 0) or np.any(caps < 0) or not np.isfinite(caps).all():
        raise ValueError('invalid_path_grid')
    limits = caps.copy(); limits[-1] = 0.
    constraints = []
    for i, h in enumerate(np.diff(s)):
        rows = []
        for end in (0, 1):
            q1, q2 = dq[i + end], ddq[i + end]
            a = (q2 if end == 0 else 0.) - q1 / (2 * h)
            b = (q2 if end == 1 else 0.) + q1 / (2 * h)
            for sign in (-1., 1.):
                rows.extend(zip(sign * a, sign * b, acceleration))
        constraints.append(rows)
    for i in reversed(range(len(s) - 1)):
        limits[i] = eliminate_next(constraints[i], limits[i+1], limits[i])
    speeds2 = np.zeros(len(s))
    for i, rows in enumerate(constraints):
        lo, hi = 0., limits[i+1]
        for a, b, c in rows:
            rem = c - a * speeds2[i]
            if b > 1e-14:
                hi = min(hi, rem / b)
            elif b < -1e-14:
                lo = max(lo, rem / b)
            elif rem < -1e-8:
                raise ValueError('unreachable_forward_state')
        if hi < lo - 1e-8:
            raise ValueError('unreachable_forward_state')
        speeds2[i+1] = max(0., hi)
    speed = np.sqrt(speeds2)
    denom = speed[:-1] + speed[1:]
    if np.any(denom <= 1e-14):
        raise ValueError('zero_speed_interval')
    time = np.r_[0., np.cumsum(2 * np.diff(s) / denom)]
    return dict(time_s=time, squared_speed=speeds2, controllable_upper=limits)


def frozen_preflight(root):
    """A fixed20mm VBC path with any smaller gap has no retiming solution."""
    enabled('CARE_ROUND17_TIME_BOUND')
    out = stage(root) / 'time'
    out.mkdir(exist_ok=True)
    rows = []
    for tag in X:
        m, folder = metric(root, tag)
        file = folder / (tag + '_physical.npz')
        z = np.load(file)
        end = m['clock']['arm_clock_ns'] + round(m['M0_first_qualified_sim_s'] * 1e9)
        ids = np.flatnonzero(z['t_ns'] <= end)
        d = z['distances_m'][ids]
        k, l = np.unravel_index(d.argmin(), d.shape)
        j = int(ids[k]); cell = z['nearest_cells'][j, l]
        row = dict(tag=tag, path_source_sha256=sha(file),
            actual_arrival_s=m['M0_first_qualified_sim_s'],
            measured_joint_path_length_rad=float(np.linalg.norm(np.diff(z['q'][ids], axis=0), axis=1).sum()),
            T0_fixed_vbc_margin_m=.020, minimum_unknown_center_distance_m=float(d[k, l]),
            first_static_refusal=None, T0_geometric_precheck_passed=bool(d.min() >= .020),
            T0_timing_selfcheck_passed=None)
        bad = np.argwhere(d < .020)
        if len(bad):
            a, b = map(int, bad[0]); j = int(ids[a])
            row['first_static_refusal'] = dict(
                elapsed_sim_s=(int(z['t_ns'][j]) - m['clock']['arm_clock_ns']) / 1e9,
                link=str(z['links'][b]), q=z['q'][j].tolist(),
                distance_m=float(d[a,b]), required_m=.020,
                cell=z['nearest_cells'][j,b].tolist(), map_stamp_ns=int(z['map_stamp_ns'][j]),
                reason='Fixed geometric20mm margin cannot be repaired by time scaling')
        rows.append(row)
        save(out / (tag + '_T0_preflight.json'), row)
    failed = [r for r in rows if not r['T0_geometric_precheck_passed']]
    result = dict(rows=rows, T_stopped=bool(failed), online_global_stop=False,
        scope='Literal requested T0 fixed20mm VBC against measured path and native temporal UNKNOWN map. '
              'Frozen execution actually uses10mm and recovery rules; this must not be silently substituted for requested20mm.',
        reason='T0 preflight infeasible on measured donor paths; only T stops per plan' if failed else 'Retiming still required')
    save(out / 'preflight.json', result)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workspace',type=Path)
    print(frozen_preflight(p.parse_args().workspace))
