"""Measure the frozen GCDF on original occupied request pairs and aligned subcells."""
import itertools
import time
import numpy as np
from common33 import OUT, STUDY, read, save
from cube_rejections32 import batches
from map_resolution import FrozenGeometry


def run():
    geometry=FrozenGeometry()
    torch=geometry.torch
    robot=geometry.network.model
    root=STUDY/'viscdf_round31/P3/rejection_truth'
    offsets=np.array(list(itertools.product((-.0125,.0125),repeat=3)))
    collected=[]
    for path in sorted(root.glob('c*.json')):
        truth=read(path)
        if 'summary' not in truth:
            continue
        tag=truth['summary']['tag']
        original,source=batches(tag,truth['summary']['capture_sha256'])
        loaded=[v for v in original.values() if not v['malformed'] and
                np.asarray(v['source_type']).size and any(np.asarray(v['source_type'])==1)]
        picks=np.unique(np.linspace(0,len(loaded)-1,min(3,len(loaded)),dtype=int)) if loaded else []
        for index in picks:
            batch=loaded[index]
            mask=np.asarray(batch['source_type'])==1
            p=np.asarray(batch['point_flat'],float).reshape(-1,3)[mask]
            q=np.asarray(batch['q_linearization_flat'],float).reshape(-1,7)[mask]
            coarse=np.column_stack((p,q)).astype(np.float32)
            fine=np.column_stack(((p[:,None,:]+offsets[None]).reshape(-1,3),
                                  np.repeat(q,8,axis=0))).astype(np.float32)
            trials=[]
            with torch.inference_mode():
                for x in (coarse,fine):
                    a=torch.from_numpy(x)
                    robot(a[:256])
                    start=time.perf_counter_ns()
                    for k in range(0,len(a),1024):
                        robot(a[k:k+1024])
                    trials.append(dict(pairs=len(x),batches=(len(x)+1023)//1024,
                                       network_ms=(time.perf_counter_ns()-start)/1e6))
            collected.append(dict(tag=tag,batch_stamp_ns=batch['batch_stamp_ns'],modes=trials))
    rollups=[]
    for index in (0,1):
        values=[r['modes'][index] for r in collected]
        rollups.append({k:np.percentile([v[k] for v in values],[50,95,100]).tolist()
                        for k in ('pairs','batches','network_ms')})
    save(OUT/'MR/gcdf_batch_cost.json',dict(measured_batches=len(collected),rollups=rollups,rows=collected,
        scope='Original occupied GCDF request pairs versus all eight aligned subcell centers at the same q. Raw model inference only, before reselection or production pair cap; fine columns are workload stress bounds.'))
    print('MR3_GCDF_QUERY',len(collected),flush=True)


if __name__=='__main__':
    run()
