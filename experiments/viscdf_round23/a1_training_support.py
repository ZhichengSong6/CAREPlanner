"""Trace S0/S1 errors against the actual per-head supervision support.

The finite q0 library support is a training mask, never a proof of geometric
unreachability. D2 points differ from the training lattice; report an explicit
eight-neighbour coverage proxy and keep mixed cells separate.
"""
import itertools
import json
import sys
import numpy as np
from common import ROOT, WORKTREE, OLD, OUT, sha, save
from a1_ladder import stats
from exclusive_compute import allocation

def run():
    data=ROOT/'src/care_visibility_cdf/data/visibility_yiming_style_grid30_q20000_k500_fovonly.npz'
    with np.load(data,allow_pickle=False) as f:
        x=f['x'];valid=f['valid_fov'];has=valid.any(axis=1)
        fields={k:f[k].tolist() for k in ['q_min','q_max','sensor_frames','sensor_chain_masks','grid_shape']}
    shape=tuple(fields['grid_shape']);axes=[np.unique(x[:,i]) for i in range(3)]
    # Do not assume the stored point order; populate the tensor by coordinates.
    lattice=np.zeros(shape+(8,),bool)
    index=tuple(np.searchsorted(axes[i],x[:,i]) for i in range(3));lattice[index]=has
    assert int(np.prod(shape))==len(x)
    with np.load(OLD/'A1/D2/pairs.npz') as f:
        p=f['p'];pred=f['prediction'][:,1:]>=0;o1=f['O1'];o2=f['O2'];o3=f['O3']
    lower=[];upper=[]
    for i in range(3):
        lo=np.clip(np.searchsorted(axes[i],p[:,i],side='right')-1,0,len(axes[i])-1)
        hi=np.clip(np.searchsorted(axes[i],p[:,i],side='left'),0,len(axes[i])-1)
        lower.append(lo);upper.append(hi)
    neighbours=[]
    for bits in itertools.product((0,1),repeat=3):
        neighbours.append(lattice[tuple((upper if bits[i] else lower)[i] for i in range(3))])
    support=np.stack(neighbours,axis=1).sum(axis=1)
    rows=[]
    for h in range(8):
        fp=pred[:,h]&~o1[:,h]
        for group,mask in [('none_of_8_neighbours',support[:,h]==0),('all_8_neighbours',support[:,h]==8),
                           ('mixed_neighbours',(support[:,h]>0)&(support[:,h]<8))]:
            if not mask.any():continue
            for level,truth in [('O1',o1),('O2',o2),('O3',o3)]:
                rows.append(dict(head='S'+str(h),group=group,oracle=level,
                    O1_false_visible_count=int((fp&mask).sum()),O1_false_visible_fraction=float((fp&mask).sum()/max(1,fp.sum())),
                    **stats(pred[mask,h],truth[mask,h])))
    save(OUT/'A1prime/training_support.json',dict(dataset_fields=fields,training_points=len(x),
        points_with_q0_per_sensor=has.sum(axis=0).tolist(),rows=rows,
        training_support_definition='valid_fov.any(axis=1), the exact stored per-point/sensor mask used by the target decoder',
        D2_proxy='All eight enclosing training-grid vertices have q0 / none have q0 / mixed. Finite library support is not geometric unreachability.',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [
            ROOT/'experiments/hierarchical9_scratch_v1/objective.py',
            ROOT/'src/care_visibility_cdf/scripts/train_per_sensor_visibility_cdf.py',
            ROOT/'src/care_visibility_cdf/scripts/train_signed_visibility_cdf_pairwise_replace.py']},
        full_training_dataset_sha256=sha(data)))
    print('training support',has.sum(axis=0).tolist(),flush=True)

if __name__=='__main__':
    with allocation('A1prime_training_support'):run()
