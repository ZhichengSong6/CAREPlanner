"""Compare the original dense wrist result with sparse pairs on retained trajectories."""
import argparse,os,time
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
from scipy.spatial import cKDTree
from known_ground import load_robot_frames
from compute_fixed_mount_mask import RobotGeometry
from wrist_sparse import approaching_cells
from batched_body import _primitive_distances
from round16_evidence import X,runtime,archive,signed_samples,output
from slow_motion_solves import trajectories
from audit_mount_envelope import replay
from run_round8_regression import save


def dense(body,measured,swept,grid,tree,margin):
    q=np.vstack((measured,np.unique(swept,axis=0)));initial=np.full(len(grid),np.inf);later=initial.copy()
    for ids,d in _primitive_distances(body,q,grid,tree,search_margin=margin):
        np.minimum.at(initial,ids,d[0]);np.minimum.at(later,ids,d[1:].min(axis=0))
    crossing=np.flatnonzero(later<np.minimum(initial,margin)-1e-5)
    return crossing[np.argsort(later[crossing],kind='stable')]


def run(root):
    grid=replay.COORDS;tree=cKDTree(grid);rows=[]
    for tag in X:
        path=runtime(root,tag)/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        robot=RobotGeometry(path);_,_,frames,rotations=load_robot_frames(str(path))
        body=SimpleNamespace(task_model=SimpleNamespace(kinematics=SimpleNamespace(frames=frames,rotations=rotations)),
             primitives=[p for p in robot.primitives if p['link'].startswith('wrist_link')])
        with ZipFile(archive(root,tag)) as z:curves=trajectories(z,'committed_trajectory')
        for owner,path in curves.items():
            t,q,v,a=signed_samples(path,dt=.025)
            stop=abs(v)/.5;local=np.minimum(np.linspace(0,1,9)[None,:,None]*stop.max(axis=1)[:,None,None],stop[:,None,:])
            swept=np.vstack((q,(q[:,None,:]+v[:,None,:]*local-.5*np.sign(v[:,None,:])*.5*local**2).reshape(-1,7)))
            before=time.monotonic_ns();old=dense(body,q[0],swept,grid,tree,.020);middle=time.monotonic_ns()
            new=approaching_cells(body,q[0],swept,grid,tree,.020);after=time.monotonic_ns()
            rows.append(dict(tag=tag,owner=owner,same_ordered_cells=bool(np.array_equal(old,new)),old_cells=len(old),new_cells=len(new),
                             dense_ms=(middle-before)/1e6,sparse_ms=(after-middle)/1e6))
        print(tag,len(curves),sum(not r['same_ordered_cells'] for r in rows if r['tag']==tag),flush=True)
    summary=dict(trajectories=len(rows),identical=sum(r['same_ordered_cells'] for r in rows),rows=rows,
        timings_ms={k:{'p'+str(p):float(np.percentile([r[k] for r in rows],p)) for p in (50,90,99)} for k in ('dense_ms','sparse_ms')},
        scope='Retained signed trajectories plus analytical stopping samples. Same inputs to both methods; measured-start and online scheduling are not counterfactually inferred.')
    save(output(root)/'f5/wrist_replay.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args();run(a.workspace)
