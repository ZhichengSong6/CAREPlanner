"""Attribute the failed finite PGb search to native link/cell requirements."""
import json
import numpy as np
from common import ROOT,OUT,save,sha
from pgb import cached,closure,serial
from b3_probe import Probe
from s2_validate import POINTS


def run():
    folder=OUT/'PGb';closure.output=lambda root:folder;cached.stage=lambda root:folder;serial.stage=lambda root:folder
    model,_,pool=cached.source_inputs(ROOT)
    q=pool['q'];probe=Probe();required=probe.values(np.zeros(7))[:,2]
    batch=folder/'p2/uniform_batch/B3_alpha1.0_r0/closure.npz'
    with np.load(batch) as z:
        reached=np.flatnonzero(z['reached']);nearest=int(reached[np.argmin(np.linalg.norm(q[reached]-model.goal_q,axis=1))]);known_batch=z['known'].copy()
    with np.load(folder/'p2/uniform_paths/B3_alpha1.0_r0/path.npz') as z:
        last=z['q'][-1].copy();known_serial=z['known'][-1].copy()
    poses=[('goal_in_final_batch_map',model.goal_q,known_batch),('nearest_connected_node_to_goal',q[nearest],known_batch),
           ('last_serial_view',last,known_serial)]
    records=[]
    for name,pose,known in poses:
        distances=probe.distances(pose,POINTS)[0];links=[]
        for i,link in enumerate(probe.links):
            ids=np.flatnonzero(~known & (distances[:,i]<required[i]))
            links.append(dict(link=link,r0_m=float(required[i]),blocking_cells=len(ids),
                below_h_cells=int(np.sum(distances[ids,i]<.005)),minimum_unknown_distance_m=float(distances[~known,i].min()),
                cells=[dict(id=int(k),point_m=POINTS[k].tolist(),distance_m=float(distances[k,i])) for k in ids]))
        records.append(dict(pose=name,q=np.asarray(pose).tolist(),known_cells=int(known.sum()),links=links))
    save(folder/'failure_link_attribution.json',dict(rows=records,nearest_connected_node=nearest,
         B3_sha256=sha(OUT/'B3/brake_table_B3.json'),diagnostic_only=True,
         note='B3 controller-binding qualification failed after this offline diagnostic. These are local link/cell witnesses, not a global infeasibility or causal proof of the finite graph failure.'))
    pool.close()
    print([(r['pose'],[(l['link'],l['blocking_cells']) for l in r['links']]) for r in records],flush=True)


if __name__=='__main__':run()
