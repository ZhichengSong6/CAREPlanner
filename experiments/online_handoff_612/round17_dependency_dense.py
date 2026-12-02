"""Shared actual >=25mm ray witnesses for every final dense-roadmap boundary cell."""
import argparse,ctypes as ct,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from audit_mount_envelope import replay
from brake_start_trials import joint_limits
from round14_bootstrap import packed
from round17_closure import source_inputs
from round17_protocol import stage,enabled,sha
from run_round8_regression import load,save


class Observer:
    def __init__(self,model,targets,lib):
        self.m=model;self.targets=np.array(targets,dtype=np.int32);self.centers=np.ascontiguousarray(replay.LO+np.column_stack(np.unravel_index(targets,replay.SHAPE))*replay.RES)
        self.lib=ct.CDLL(str(lib));a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
        self.lib.potential_rays.argtypes=[a,a,ct.c_int,a,ct.c_int,i];self.lib.potential_rays.restype=ct.c_int
        self.lib.guarded_chords.argtypes=[a,a,i,a,ct.c_int,a,ct.c_int,a,b,b,a,ct.c_int,b,b,b]
        self.known=np.ones(replay.N,np.uint8);self.known[model.mask]=0
    def batch(self,q,subset=True):
        m=self.m;visual,heads=m.opt.frames(q);body=m.body(q);result=np.zeros((len(q),len(self.targets)),bool)
        for k in range(len(q)):
            state=np.zeros(replay.N,np.uint8);no=state.copy();visible=np.zeros(len(self.targets),np.uint8)
            R=body[k,:,:3,:3].transpose(0,2,1)
            for head in heads[k]:
                optical=np.ascontiguousarray(head[:3]);ids=np.empty(len(m.opt.pixels),np.int32)
                n=self.lib.potential_rays(optical,m.opt.pixels,len(ids),self.centers,len(self.targets),ids) if subset else len(ids)
                if not n:continue
                pixels=np.ascontiguousarray(m.opt.pixels[ids[:n]]) if subset else m.opt.pixels
                depths,_,classes=m.opt.rays(visual[k],head,pixels)
                local=np.empty((len(body[k]),3,4));local[:,:,:3]=R@head[:3,:3];local[:,:,3]=(R@(head[:3,3]-body[k,:,:3,3])[:,:,None])[:,:,0]
                self.lib.guarded_chords(optical,np.ascontiguousarray(local),m.kinds,m.sizes,len(body[k]),pixels,len(pixels),np.ascontiguousarray(depths),np.ascontiguousarray(classes),self.known,self.centers,len(self.targets),state,no,visible)
            result[k]=(visible!=0)&(state[self.targets]!=2)&((state[self.targets]==1)|(no[self.targets]!=0))&~m.mask[self.targets]
        return result


def run(root,goal=100000,maximum=2000000):
    enabled('CARE_ROUND17_P2');out=stage(root)/'p2';dest=out/'dependency_dense';dest.mkdir(exist_ok=True)
    if (dest/'result.json').exists():return load(dest/'result.json')
    model,variants,pool=source_inputs(root);known={};boundary={}
    for mode in ('h','r0'):
        with np.load(out/'dense'/('P291_dense_complete_'+mode)/'closure.npz') as z:known[mode]=z['known'].copy();boundary[mode]=z['boundary_cells'].copy()
    targets=np.union1d(boundary['h'],boundary['r0']).astype(np.int32);observer=Observer(model,targets,out/'visibility_batch.so');nt=len(targets)
    rng=np.random.default_rng(62717058);limits=joint_limits(model.geom)
    prior=np.load(out/'dependency/18805/q.npy',mmap_mode='r');test=np.vstack((model.q0,np.asarray(prior[:20]),pool['q'][:9]))
    full=observer.batch(test,False);fast=observer.batch(test,True)
    save(dest/'selector_validation.json',dict(poses=len(test),target_cells=nt,full_selected_equal=bool(np.array_equal(full,fast)),full_true=int(full.sum()),binary_sha256=sha(out/'visibility_batch.so')))
    if not full.any() or not np.array_equal(full,fast):raise ValueError('Targeted rays changed native visibility or positive validation absent')
    counts=np.zeros(nt,np.int64);seeds=[[] for _ in targets];blocked={mode:[Counter() for _ in targets] for mode in known};unblocked={mode:np.zeros(nt,np.int64) for mode in known};invalid={mode:np.zeros(nt,np.int64) for mode in known}
    witnesses={mode:{} for mode in known};known_bits={m:packed(k) for m,k in known.items()};seen=set();attempted=accepted=0;batch=0
    def consume(q,vis,hard,reserve,valid,index):
        nonlocal accepted
        for j in range(nt):
            ix=np.flatnonzero(vis[:,j])[:max(0,goal-int(counts[j]))]
            if not len(ix):continue
            counts[j]+=len(ix)
            if len(seeds[j])<128:seeds[j].extend(q[ix[:128-len(seeds[j])]].copy())
            for mode,bits in [('h',hard),('r0',reserve)]:
                missing=bits[ix]&~known_bits[mode];cols=np.flatnonzero(missing.any(axis=0))
                if len(cols):
                    unpack=np.unpackbits(np.ascontiguousarray(missing[:,cols]).view(np.uint8),axis=1,bitorder='little')
                    ids=(cols[:,None]*64+np.arange(64)).ravel();ok=ids<replay.N;ids=ids[ok];unpack=unpack[:,ok]
                    nonzero=unpack.any(axis=0);ids=ids[nonzero];unpack=unpack[:,nonzero]
                    blocked[mode][j].update({int(y):int(n) for y,n in zip(ids,unpack.sum(axis=0)) if n})
                    for k,y in enumerate(ids):
                        key=(j,int(y))
                        if key not in witnesses[mode]:
                            local=int(np.flatnonzero(unpack[:,k])[0]);witnesses[mode][key]=dict(pose_index=index+int(ix[local]),q=q[ix[local]].tolist())
                eligible=(valid[ix]&(1 if mode=='h' else 2))!=0
                unblocked[mode][j]+=int((eligible&~missing.any(axis=1)).sum());invalid[mode][j]+=int((~eligible).sum())
        accepted+=len(q)
    # Resume only exact retained witness chunks; no recomputed/invented observation counts.
    for file in sorted(dest.glob('chunk_*.npz')):
        with np.load(file) as z:
            q=z['q'];vis=z['visible'];consume(q,vis,z['hard'],z['reserve'],z['valid'],accepted);seen.update(row.tobytes() for row in q)
            rng.bit_generator.state=json.loads(str(z['rng_state']))
            attempted=int(z['attempted']);batch+=1
    while int(counts.min())<goal and attempted<maximum:
        n=min(256,maximum-attempted)
        if attempted<len(prior):q=np.array(prior[attempted:min(len(prior),attempted+n)])
        else:
            q=rng.uniform(limits[:,0],limits[:,1],(n,7))
            deficits=np.flatnonzero(counts<goal)
            for k in range(int(.95*n)):
                j=int(deficits[rng.integers(len(deficits))])
                if seeds[j]:q[k]=np.clip(seeds[j][rng.integers(len(seeds[j]))]+rng.normal(0,.02,7),limits[:,0],limits[:,1])
        attempted+=len(q);unique=[]
        for row in q:
            key=row.tobytes()
            if key not in seen:seen.add(key);unique.append(row)
        if not unique:continue
        q=np.array(unique);clear=model.opt.self_clear(q);q=q[clear]
        if not len(q):continue
        vis=observer.batch(q);keep=vis[:,counts<goal].any(axis=1);q=q[keep];vis=vis[keep]
        if len(q):
            hard,reserve,valid=model.requirements(q);index=accepted;consume(q,vis,hard,reserve,valid,index)
            np.savez_compressed(dest/('chunk_%07d.npz'%batch),q=q,visible=vis,hard=hard,reserve=reserve,valid=valid,attempted=attempted,rng_state=json.dumps(rng.bit_generator.state));batch+=1
        if batch%10==0:
            save(dest/'progress.json',dict(attempted=attempted,retained_unique_poses=accepted,counts={str(x):int(n) for x,n in zip(targets,counts)},goal_per_cell=goal))
            print('boundary witnesses',attempted,accepted,'min/max',int(counts.min()),int(counts.max()),'completed',int((counts>=goal).sum()),'/',nt,flush=True)
    result=dict(target_cells=targets.tolist(),goal_per_cell=goal,attempted=attempted,retained_unique_poses=accepted,all_counts_met=bool(np.all(counts>=goal)),structural_dependency_certificate=False,conclusion='still_uncertain',
        scope='Every kept candidate has an actual mesh-cast ray with>=25mm chord and native near-guard+25mm writes, under optimistic other near cells. Poses obey joint bounds and native self-collision model. Finite sampled dependencies are not a global structural impossibility certificate.',cells=[])
    for j,x in enumerate(targets):
        result['cells'].append(dict(cell=int(x),center_m=observer.centers[j].tolist(),observational_candidates=int(counts[j]),
          modes={mode:dict(in_final_boundary=bool(x in boundary[mode]),native_invalid=int(invalid[mode][j]),no_unknown_at_pose=int(unblocked[mode][j]),
              unknown_blockers=[dict(cell=int(y),count=int(n),first_witness=witnesses[mode].get((j,int(y)))) for y,n in blocked[mode][j].most_common()]) for mode in known}))
    save(dest/'result.json',result);print('Complete',result['all_counts_met'],flush=True);return result

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--count',type=int,default=100000);p.add_argument('--maximum',type=int,default=2000000);a=p.parse_args();run(a.workspace,a.count,a.maximum)
