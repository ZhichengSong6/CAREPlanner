"""Positive-only incremental closure witnesses; every geometry/guard dependency retained."""
import hashlib
from pathlib import Path
import numpy as np
from audit_mount_envelope import replay
from round14_bootstrap import WORDS,packed
from run_round8_regression import load,save,digest


def unpack(bits):return np.unpackbits(bits.view(np.uint8),bitorder='little')[:replay.N].astype(bool)


def apply_observation(known,near,free,occupied,mask):
    chosen=np.r_[True,known[near]]
    bits=np.bitwise_or.reduce(free[chosen],axis=0)
    return (known|(unpack(bits)&~mask))&~unpack(occupied)


class Certificate:
    def __init__(self,model,pool,mode,folder):
        self.model=model;self.mode=mode;self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.steps=[];self.arrays={};self.prior=None
        self.identity=dict(mode=mode,geometry_sha256=model.geom.sha,r0_m=model.r.tolist(),
             pool_sha256=hashlib.sha256(np.asarray(pool['q']).tobytes()).hexdigest(),
             mask_sha256=hashlib.sha256(model.mask.tobytes()).hexdigest(),configuration=model.configuration,optics=model.opt.optics,guard_implementation=model.symbolic.name,kind='positive_only_fixed_native_dependency_witness')
    def observed(self,poses):
        grouped={};base=np.zeros(WORDS,np.uint64);occupied=base.copy()
        for q in poses:
            near,free,occ,guards,counts=self.model.static_data(q)
            base|=free[0];occupied|=occ
            for cell,bits in zip(near,free[1:]):
                if int(cell) not in grouped:grouped[int(cell)]=bits.copy()
                else:grouped[int(cell)]|=bits
        near=np.array(sorted(grouped),np.int32)
        matrix=np.vstack([base]+[grouped[int(i)] for i in near])
        prefix='step%d_'%len(self.steps)
        self.arrays.update({prefix+'near':near,prefix+'free':matrix,prefix+'occupied':occupied})
        self.steps.append('observation')
    def reachable(self,bits,reached,parent,edges):
        required=np.bitwise_or.reduce(bits[reached],axis=0) if np.any(reached) else np.zeros(WORDS,np.uint64)
        for node,previous in parent.items():
            if previous is None or not reached[node]:continue
            edge,valid=edges[tuple(sorted((int(node),int(previous))))]
            if not valid:raise ValueError('Invalid edge in native connected-component certificate')
            required|=edge
        self.arrays['step%d_required'%len(self.steps)]=required
        self.steps.append('requirements')
    def replay(self,prior):return replay_steps(prior,self.steps,self.arrays,self.model.mask)
    def finish(self,prior,known):
        outcome=self.replay(prior)
        if not outcome['arrived'] or not np.array_equal(outcome['known'],known):
            raise ValueError('Incremental certificate differs from full native closure final map')
        temp=self.folder/'candidate.tmp.npz';np.savez_compressed(temp,**self.arrays)
        fingerprint=digest(temp);file=self.folder/(fingerprint+'.npz')
        if file.exists():temp.unlink()
        else:temp.rename(file)
        save(file.with_suffix('.json'),dict(identity=self.identity,steps=self.steps,
            certified_prior_sha256=hashlib.sha256(prior.tobytes()).hexdigest(),
            exact_full_native_map_equal=True,proof_sha256=fingerprint))
        save(self.folder/'latest.json',dict(file=file.name))


def replay_steps(prior,steps,arrays,mask):
    known=prior.copy();occupied=np.zeros(WORDS,np.uint64)
    for index,kind in enumerate(steps):
        prefix='step%d_'%index
        if kind=='requirements':
            if np.any(arrays[prefix+'required']&~packed(known)):
                return dict(arrived=False,failed_step=index,known=known)
        else:
            occupied|=arrays[prefix+'occupied']
            known=apply_observation(known,arrays[prefix+'near'],arrays[prefix+'free'],occupied,mask)
    return dict(arrived=True,known=known)


class ReplayCache:
    def __init__(self,model,pool,mode,folder):
        self.prototype=Certificate(model,pool,mode,folder);self.file=None;self.arrays=None;self.meta=None
    def attempt(self,prior):
        folder=self.prototype.folder;pointer=folder/'latest.json'
        if not pointer.exists():return None
        file=folder/load(pointer)['file']
        if self.file!=file:
            self.meta=load(file.with_suffix('.json'))
            if self.meta['identity']!=self.prototype.identity or digest(file)!=self.meta['proof_sha256']:
                raise ValueError('Wrong native geometry/pool/mode certificate identity')
            with np.load(file) as z:self.arrays={k:z[k] for k in z.files}
            self.file=file
        result=replay_steps(prior,self.meta['steps'],self.arrays,self.prototype.model.mask)
        if not result['arrived']:return None
        return dict(arrived=True,known_final=int(result['known'].sum()),iterations=sum(s=='requirements' for s in self.meta['steps']),
             incremental_positive_witness=True,certificate_file=str(file),certificate_sha256=self.meta['proof_sha256'],
             scope='Replayed unchanged native node/edge distance requirements and every near-guard-conditioned observation; no new sampling. Failure always falls back to full search.')
