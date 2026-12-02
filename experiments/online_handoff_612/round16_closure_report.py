"""Classify sampled closure boundaries with optical witnesses, never claim global impossibility."""
import argparse,ctypes as ct
from collections import Counter
from pathlib import Path
import numpy as np
from round16_closure import Closure
from round16_mesh_oracle import MeshOracle
from audit_mount_envelope import replay
from oracle_path import LINKS
from run_round8_regression import STUDY,load,save

def report(root):
    out=root/STUDY/'612_round16/p2';model=Closure(root,'G1');pool=np.load(model.out/'pool.npz');q=pool['q'];reports=[]
    _,heads=model.opt.frames(q);points=replay.COORDS;corner=np.array(np.meshgrid(*[[-.025,.025]]*3)).reshape(3,-1).T
    for path in sorted(model.out.glob('*/result.json')):
        r=load(path);dest=path.parent;z=np.load(dest/'closure.npz');known=z['known'];reached=z['reached'];details=[]
        mode=r['distance'];bits=pool['hard' if mode=='h' else 'reserve'];valid=(pool['valid']&(1 if mode=='h' else 2))!=0
        for cell in z['boundary_cells']:
            cell=int(cell);point=points[cell];delta=point-heads[:,:,:3,3];local=np.einsum('nhi,nhij->nhj',delta,heads[:,:,:3,:3]);depth=local[:,:,2]
            slope=np.max(abs(model.opt.pixels),axis=0);in_fov=(depth>0)&(abs(local[:,:,0])<=np.maximum(depth,0)*slope[0]+.044)&(abs(local[:,:,1])<=np.maximum(depth,0)*slope[1]+.044)
            usable=in_fov&(depth>=.15-.044)&(depth<=.75+.044)&valid[:,None]
            candidates=np.argwhere(usable);failures=Counter();witness=None;checked=0
            score=np.linalg.norm(local[candidates[:,0],candidates[:,1],:2],axis=1)+abs(depth[candidates[:,0],candidates[:,1]]-.35) if len(candidates) else []
            for k in np.argsort(score)[:128]:
                index,head_index=map(int,candidates[k]);visual,allheads=model.opt.frames(q[index]);head=allheads[0,head_index];body=model.body(q[index])[0]
                c=(point+corner-head[:3,3])@head[:3,:3]
                if np.any(c[:,2]<=.001):pixels=model.opt.pixels
                else:
                    uv=c[:,:2]/c[:,2,None];mask=np.all((model.opt.pixels>=uv.min(axis=0))&(model.opt.pixels<=uv.max(axis=0)),axis=1);pixels=model.opt.pixels[mask]
                if not len(pixels):failures['step_grid_misses_voxel']+=1;continue
                depths,objects,classes=model.opt.rays(visual[0],head,pixels=pixels);R=body[:,:3,:3].transpose(0,2,1);localbody=np.empty((len(body),3,4));localbody[:,:,:3]=R@head[:3,:3];localbody[:,:,3]=(R@(head[:3,3]-body[:,:3,3])[:,:,None])[:,:,0]
                state=np.zeros(replay.N,np.uint8);no=state.copy();counts=np.zeros(3,np.int32)
                model.lib.closure_guarded_map(np.ascontiguousarray(head[:3]),np.ascontiguousarray(localbody),model.kinds,model.sizes,len(body),np.ascontiguousarray(pixels),len(depths),depths,classes,np.ascontiguousarray(known,dtype=np.uint8),state,no,counts);checked+=1
                if state[cell]!=2 and (state[cell]==1 or no[cell]):
                    missing=np.unpackbits((bits[index]&~np.packbits(np.pad(known,(0,len(bits[index])*64-len(known))).reshape(-1,8),axis=1,bitorder='little').ravel().view(np.uint64)).view(np.uint8),bitorder='little')[:replay.N]
                    blockers=np.flatnonzero(missing).tolist();witness=dict(index=index,sensor=head_index,q=q[index].tolist(),already_connected=bool(reached[index]),configuration_unknown_blockers=blockers)
                    break
                failures['near_point_guard' if counts[1] else 'self_occlusion' if np.any((classes==2)&(depths<depth[index,head_index])) else 'world_surface_or_endpoint_or_sampling']+=1
            if witness:
                reason='requires_unknown_for_this_viewpoint' if witness['configuration_unknown_blockers'] else 'roadmap_connection_not_found'
            elif not np.any(in_fov&valid[:,None]):reason='outside_fov_in_sampled_pose_set'
            elif not len(candidates) and np.any(in_fov&(depth<.15)&valid[:,None]):reason='minimum_range_in_sampled_pose_set'
            elif failures and failures['self_occlusion']==sum(failures.values()):reason='self_occlusion_in_checked_viewpoints'
            else:reason='unresolved_after_bounded_optical_search'
            # Attribute a boundary to the closest moving link in the road-map configuration which requires it.
            word,bit=divmod(cell,64);requiring=np.flatnonzero(((bits[:,word]>>np.uint64(bit))&1)&valid)
            link=None;distance=None
            if len(requiring):
                poses=model.geom.poses(LINKS[1:],q[requiring[:1]]);best=(float('inf'),None)
                from compute_fixed_mount_mask import distance as primitive_distance
                for name in LINKS[1:]:
                    for part in model.geom.geometry_by_link[name]:
                        T=poses[name][0]@part['origin'];d=float(primitive_distance(part,(point-T[:3,3])@T[:3,:3]))
                        if d<best[0]:best=(d,name)
                distance,link=best
            details.append(dict(cell=cell,center_m=point.tolist(),link=link,distance_m=distance,reason=reason,optical_witness=witness,checked_viewpoints=checked,first_failure_counts=dict(failures),global_impossibility_proven=False))
        sequence=load(dest/'sequence.json');goal=[x for x in sequence if 'target_chain' in x];indices=[v['index'] for phase in sequence for v in phase.get('viewpoints',[])];export=[dict(q=q[v['index']].tolist(),new_cells=v['new_cells'],iteration=phase['iteration']) for phase in sequence for v in phase.get('viewpoints',[])]
        save(dest/'viewpoint_sequence.json',dict(viewpoints=export,goal_chain=[q[i].tolist() for phase in goal for i in phase['target_chain']],scope='Viewpoints each connected under their iteration map; observation-to-observation routes not serialized. This is an evidence-growth sequence, not a time-certified executable mission.'))
        r.update(exhausted_iterations=[h['iteration'] for h in r['history'] if h['projected_new']<2000],boundary_details=details,
            boundary_by_reason=dict(Counter(x['reason'] for x in details)),boundary_by_link=dict(Counter(x['link'] for x in details)),
            boundary_by_height=dict(Counter(str(int(np.floor(x['center_m'][2]/.25))*.25) for x in details)),
            observation_viewpoints=len(indices),goal_chain_joint_length_rad=float(sum(np.linalg.norm(np.diff(q[phase['target_chain']],axis=0),axis=1).sum() for phase in goal)),
            observation_mission_joint_length_rad=None,observation_mission_length_reason='Pairwise certified observation routes are not serialized; do not report straight-line jumps as a valid mission path')
        save(dest/'result.json',r);reports.append(r);print(dest.name,r['arrived'],r['boundary_by_reason'],flush=True)
    save(out/'closure_summary.json',dict(rows=reports,global_negative_proof=False,scope='Finite50000-node sampled closures. Missing views are bounded-search outcomes, not universal sensor impossibility.'))
    # Resolve the historical primitive proxy self-collision witness against actual meshes.
    old=load(root/STUDY/'612_round15/p2/positive_control_blockers.json')['records'][0];pose=np.array(old['q']);body,_=model.opt.frames(pose)
    a=model.opt.links.index('wrist_link1');b=model.opt.links.index('wrist_link3')
    gap=model.opt.meshlib.mesh_distance(model.opt.parts[a][2],np.ascontiguousarray(body[0,a]),model.opt.parts[b][2],np.ascontiguousarray(body[0,b]))
    save(out/'witness177.json',dict(q=pose.tolist(),mesh_pair=['wrist_link1','wrist_link3'],actual_mesh_gap_m=float(gap),self_clear=bool(model.opt.self_clear(pose)[0]),
        proxy_pair=['research_wrist_link1_connector','research_wrist_link3_plate'],srdf_acm='No SRDF/ACM found in either registered robot package',
        gazebo_contacts='All three recorded successful XF1n windows have zero moving contact frames; no contact at this witness',
        production_scope='No explicit independent robot-robot mesh gate found in612 or frozen pipeline. Learned GCDF remains a separate model, not replaced by this mesh test.'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);report(p.parse_args().workspace)
