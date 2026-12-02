"""Memoized exact near-guard observations and declared finite-roadmap greedy trials."""
import argparse
import hashlib
import os
import threading
from pathlib import Path
import numpy as np
from round16_closure import Closure
from round14_bootstrap import run
from round17_protocol import W, stage, enabled
from run_round8_regression import STUDY, load, save
from audit_mount_envelope import replay


class CachedClosure(Closure):
    def __init__(self, root):
        super().__init__(root,'G1')
        self.out=stage(root)/'p2';self.out.mkdir(exist_ok=True)
        self.cache=self.out/'observations';self.cache.mkdir(exist_ok=True)
        self.identities={};self.memo={};self.lock=threading.Lock()

    def observe(self, q, known):
        key=hashlib.sha256(np.asarray(q,dtype=np.float64).tobytes()).hexdigest()
        with self.lock:ids=self.identities.get(key)
        if ids is None:
            _,heads=self.opt.frames(q)
            ray=np.column_stack((self.opt.pixels,np.ones(len(self.opt.pixels))))
            ray*=.02/np.linalg.norm(ray,axis=1)[:,None]
            points=np.concatenate([head[:3,3]+ray@head[:3,:3].T for head in heads[0]])
            # Same float32 wire positions and centred-grid indexing as native.
            ids=np.unique(replay.indices(points.astype(np.float32).astype(float)))
            with self.lock:self.identities[key]=ids
        pattern=np.packbits(np.asarray(known)[ids]==1,bitorder='little').tobytes()
        digest=hashlib.sha256(pattern).hexdigest()[:20]
        token=key+'_'+digest
        with self.lock:hit=self.memo.get(token)
        if hit is not None:return hit
        file=self.cache/(token+'.npz')
        if file.exists():
            with np.load(file) as z:
                if not np.array_equal(z['near_ids'],ids) or z['pattern'].tobytes()!=pattern:
                    raise ValueError('Optical cache signature mismatch')
                result=(np.unpackbits(z['free'],bitorder='little')[:replay.N].astype(bool),
                        np.unpackbits(z['occupied'],bitorder='little')[:replay.N].astype(bool),z['counts'])
        else:
            result=super().observe(q,known)
            # Only K at these native near cells can affect closure_guarded_map.
            # Compare against the uncached implementation on initial witnesses.
            temporary=file.with_name(file.stem+'.tmp-%d-%d.npz'%(os.getpid(),threading.get_ident()))
            np.savez_compressed(temporary,near_ids=ids,pattern=np.frombuffer(pattern,np.uint8),
                 free=np.packbits(result[0],bitorder='little'),occupied=np.packbits(result[1],bitorder='little'),counts=result[2])
            os.replace(temporary,file)
        with self.lock:
            self.memo[token]=result
            if len(self.memo)>2048:self.memo.pop(next(iter(self.memo)))
        return result


def source_inputs(root):
    from round17_symbolic import SymbolicClosure
    model=SymbolicClosure(root)
    base=root/STUDY/'612_round16/p2/closure/G1'
    variants=np.load(base/'variants.npz')
    samples=np.load(base/'pool.npz')
    return model,{k:variants[k] for k in variants.files},samples


def cache_check(root):
    enabled('CARE_ROUND17_P2')
    model,variants,pool=source_inputs(root);rows=[]
    for i in (0,177,818):
        tests={k:variants[k].astype(np.uint8) for k in ('P291','Pdep','P1227')}
        tests.update(empty=np.zeros(replay.N,np.uint8),full=np.ones(replay.N,np.uint8),
                     mixed=np.random.default_rng(627).integers(0,2,replay.N).astype(np.uint8))
        for prior,known in tests.items():
            q=pool['q'][i]
            cached=model.observe(q,known);native=Closure.observe(model,q,known)
            equal=all(np.array_equal(a,b) for a,b in zip(cached,native))
            rows.append(dict(index=i,prior=prior,equal=equal))
            if not equal:raise ValueError('Cached ray rule differs from native projection')
    save(stage(root)/'p2/cache_selfcheck.json',dict(rows=rows,passed=True,implementation='native_symbolic_guard_groups',
        scope='Exact native guard geometry, FREE/OCC sets and reject counters; cache key includes every near-cell known bit'))


def greedy(root, source, limit=None):
    enabled('CARE_ROUND17_P2')
    if not load(stage(root)/'p2/cache_selfcheck.json')['passed']:raise ValueError('Optical cache unverified')
    model,variants,pool=source_inputs(root)
    small=variants['P291'];initial=variants[source]
    extras=list(map(int,np.flatnonzero(initial&~small)))
    dest=stage(root)/'p2/greedy'/source;dest.mkdir(parents=True,exist_ok=True)
    statefile=dest/'progress.json'
    progress=load(statefile) if statefile.exists() else dict(source=source,initial_extra_cells=extras,
        kept=extras.copy(),trials=[],next_index=0,completed=False,
        scope='Single-cell greedy removal relative to the declared50000-node roadmap, both h/r0; not a global minimum proof')
    edge_caches={}
    for mode in ('h','r0'):
        path=stage(root)/'p2'/('edge_cache_'+mode+'.npz');cache={}
        if path.exists():
            with np.load(path) as z:
                for key,bits,ok in zip(z['keys'],z['bits'],z['valid']):cache[tuple(map(int,key))]=(bits.copy(),bool(ok))
        edge_caches[mode]=cache
    stop=len(extras) if limit is None else min(len(extras),progress['next_index']+limit)
    for i in range(progress['next_index'],stop):
        cell=extras[i];prior=small.copy()
        prior[progress['kept']]=True;prior[cell]=False
        outcomes=[]
        for mode in ('h','r0'):
            model.out=dest/'trials'
            model.out.mkdir(exist_ok=True)
            result=run(model,pool,'%04d_cell%d'%(i,cell),prior,mode,shared_edge_cache=edge_caches[mode])
            outcomes.append(dict(mode=mode,arrived=result['arrived'],known_final=result['known_final'],iterations=result['iterations']))
        removed=all(r['arrived'] for r in outcomes)
        if removed:progress['kept'].remove(cell)
        progress['trials'].append(dict(index=i,cell=cell,removed=removed,outcomes=outcomes))
        progress['next_index']=i+1;progress['completed']=i+1==len(extras)
        save(statefile,progress)
        for mode,cache in edge_caches.items():
            if not cache:continue
            file=stage(root)/'p2'/('edge_cache_'+mode+'.npz');temporary=file.with_suffix('.tmp.npz')
            np.savez_compressed(temporary,keys=np.array(list(cache),np.int32),
                bits=np.array([r[0] for r in cache.values()]),valid=np.array([r[1] for r in cache.values()],np.uint8))
            os.replace(temporary,file)
        print(source,i+1,'/',len(extras),'kept',len(progress['kept']),'removed',removed,flush=True)
    if progress['completed']:
        prior=small.copy();prior[progress['kept']]=True
        np.savez_compressed(dest/'prior.npz',prior=prior,extra_cells=progress['kept'])
    return progress


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['cache-check','greedy'])
    p.add_argument('workspace',type=Path);p.add_argument('--source',choices=['Pdep','Palpha0.75'],default='Pdep');p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.action=='cache-check':cache_check(a.workspace)
    else:greedy(a.workspace,a.source,a.limit)
