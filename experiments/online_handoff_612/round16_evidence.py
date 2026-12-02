"""Read-only, source-stamped inputs for the Round 16 diagnostic protocol."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import open_bag
from score_hard_floor import POINT_GRID, states_from_point_grid
from monitor_grid_replay import GRID, states_from_grid
from run_round8_regression import STUDY, load, save, digest

X = ('c625xf1n014e1retry1', 'c625xf1n014e2', 'c625xf1n014e3')
Y = tuple('c625m1s014e'+str(i) for i in (1, 2, 3))
A = ('c624m1014e1retry1', 'c624m1014e2', 'c624m1014e3')


def output(root):
    p = root / STUDY / '612_round16'
    p.mkdir(exist_ok=True, parents=True)
    return p


def runtime(root, tag):
    return root / '.runtime_tmp' / tag / 'baseline/fixed/runtime'


def archive(root, tag):
    return next(runtime(root, tag).glob('*live_'+tag+'.zip'))


def metric(root, tag):
    round_no = 14 if tag.startswith('c624') else 16 if tag.startswith('c626') else 15
    files = list((root/STUDY/('612_round'+str(round_no))).glob('*/metrics/'+tag+'/metrics.json'))
    if len(files) != 1:
        raise ValueError('Expected exactly one immutable metrics input: '+tag)
    return load(files[0]), files[0].parent


def maps(root, tag):
    folder = output(root)/'cache'; folder.mkdir(exist_ok=True)
    path = folder/(tag+'_maps.npz')
    if path.exists():
        return np.load(path)
    topic = POINT_GRID if tag in X else GRID
    snapshots = {}
    with ZipFile(archive(root, tag)) as z:
        with open_bag(z.read('run/geometry_observations.bag')) as bag:
            for _, m, _ in bag.read_messages(topics=[topic]):
                key = (m.header.stamp.to_nsec(), int(m.header.seq))
                value = states_from_point_grid(m) if topic == POINT_GRID else states_from_grid(m)
                if key in snapshots and not np.array_equal(snapshots[key], value):
                    raise ValueError('Two maps claim the same identity')
                snapshots[key] = value
    if not snapshots:
        raise ValueError('No recorded full map: '+tag)
    keys = sorted(snapshots)
    np.savez_compressed(path, stamps=np.array([k[0] for k in keys], np.int64),
                        seqs=np.array([k[1] for k in keys], np.int64),
                        states=np.stack([snapshots[k] for k in keys]))
    save(path.with_suffix('.json'), dict(source_sha256=digest(archive(root, tag)),
                                      topic=topic, snapshots=len(keys)))
    return np.load(path)


def signed_samples(path, dt=.01):
    """Native nodal ramp, or its declared linear fallback; include both endpoints."""
    from signed_path_clearance import center_curve
    q, v, t = path[:, :7], path[:, 7:14], path[:, -1]/1e9
    c = center_curve(q, v, t)
    ts=[]; qs=[]; vs=[]; aa=[]
    for k, duration in enumerate(np.diff(t)):
        s=np.arange(max(1, int(np.ceil(duration/dt))))/max(1, int(np.ceil(duration/dt)))
        d=q[k+1]-q[k]
        ts.extend(t[k]+s*duration)
        qs.extend(q[k]+s[:, None]*d+4*s[:, None]*(1-s[:, None])*c[k])
        vs.extend((d+4*(1-2*s[:, None])*c[k])/duration)
        aa.extend(np.broadcast_to(-8*c[k]/duration**2, (len(s), 7)))
    ts.append(t[-1]); qs.append(q[-1]); vs.append(v[-1]); aa.append(aa[-1])
    return np.array(ts), np.array(qs), np.array(vs), np.array(aa)
