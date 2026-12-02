"""Native grid history cache keyed by exact source stamp and sequence."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import open_bag
from monitor_grid_replay import GRID,states_from_grid
from run_round8_regression import STUDY,digest,save


def history(root,tag,cache_round=15):
    folder=root/STUDY/('612_round'+str(cache_round))/'cache';folder.mkdir(exist_ok=True,parents=True);file=folder/(tag+'_grids.npz')
    if file.exists():return np.load(file)
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'))
    found={}
    with ZipFile(archive) as z:
        with open_bag(z.read('run/geometry_observations.bag')) as bag:
            for _,m,_ in bag.read_messages(topics=[GRID]):
                key=(m.header.stamp.to_nsec(),m.header.seq);state=states_from_grid(m)
                if key in found and not np.array_equal(found[key],state):raise ValueError('Native grid identity collision')
                found[key]=state
    keys=sorted(found);np.savez_compressed(file,stamps=np.array([k[0] for k in keys],np.int64),
        seqs=np.array([k[1] for k in keys],np.int64),states=np.stack([found[k] for k in keys]))
    save(file.with_suffix('.json'),dict(archive_sha256=digest(archive),grids=len(keys)))
    return np.load(file)
