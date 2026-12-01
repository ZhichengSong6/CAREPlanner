"""Characterize a failed positive control without treating finite search as proof."""
import argparse
from pathlib import Path
import numpy as np
from round15_bootstrap import PriorRetainingModel
from round14_bootstrap import packed
from oracle_path import LINKS,load_distance
from audit_mount_envelope import replay,distance
from run_round8_regression import STUDY,load,save


def describe(root):
    out=root/STUDY/'612_round15/p2';model=PriorRetainingModel(root,out);pool=np.load(out/'pool.npz');result=np.load(out/'P1227_h/closure.npz')
    known=result['known'];reached=result['reached'];unknown=~known;witness=int(pool['witness_size']);q=pool['q']
    first=next((j for j in range(witness) if not reached[j]),None);targets=[('first_unreached_witness',first),('historical_goal_witness',witness-1)];records=[]
    for name,index in targets:
        if index is None:continue
        pose=q[index];h,r,v=model.requirements(pose);missing=np.unpackbits((h[0]&~packed(known)).view(np.uint8),bitorder='little')[:replay.N].astype(bool)
        # A self-colliding pool node has empty precomputed requirement bits.
        # Recompute distances independently even for that invalid node.
        poses=model.opt.robot.poses(list(model.opt.robot.geometry_by_link),pose);items=[]
        cells=np.flatnonzero(unknown)
        for cell in cells:
            xyz=replay.COORDS[cell];pairs=[]
            for link in LINKS[1:]:
                for primitive in model.opt.robot.geometry_by_link[link]:
                    T=poses[link][0]@primitive['origin'];local=(xyz-T[:3,3])@T[:3,:3]
                    pairs.append((float(distance(primitive,local)),link,primitive['name']))
            value,link,primitive=min(pairs)
            if value<.005:items.append(dict(cell=int(cell),center_m=xyz.tolist(),link=link,primitive=primitive,distance_m=value,requirement_m=.005,occupied=bool(result['occupied'][cell])))
        body,_=model.opt.frames(pose);lib=load_distance();who=np.full(3,-1,np.int32);gap=np.zeros(1);floors=np.full((8,2),.005);floors[0]=0.
        state=known.astype(np.uint8);state[result['occupied']]=2
        code=lib.oracle_clearance(np.ascontiguousarray(body[0,:model.opt.nbody]),model.kinds,model.sizes,model.owners,model.opt.nbody,state,np.array(replay.SHAPE,np.int32),replay.LO,replay.RES,floors,who,gap)
        records.append(dict(name=name,index=index,geometrically_valid=int(v[0]),reached=bool(reached[index]),q=pose.tolist(),unknown_blockers=items,
            first_production_geometry_rejection=dict(code=int(code),who=who.tolist(),gap_m=float(gap[0]),
                primitive=model.opt.names[int(who[0])] if who[0]>=0 else None,
                second_primitive=model.opt.names[int(who[2])] if code==5 and who[2]>=0 else None)))
    report=dict(stop='P2 only: sampled P1227_h positive control failed',records=records,
        limitation='The sampled PRM and guarded sensor model differ from the historical unguarded closed-loop evidence. No structural impossibility or prior decision follows.')
    save(out/'positive_control_blockers.json',report);print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);describe(p.parse_args().workspace)
