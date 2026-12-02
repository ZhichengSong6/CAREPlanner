"""Two hundred thousand new locally biased samples, with unchanged native checks."""
import argparse
import os
from pathlib import Path
import numpy as np
from brake_start_trials import joint_limits
from round14_bootstrap import WORDS,run
from round17_closure import source_inputs
from round17_protocol import stage,enabled
from run_round8_regression import STUDY,load,save
from project_storage_budget import record


def dense(root,complete=False,only_mode=None):
    enabled('CARE_ROUND17_P2');record(root,reserve=3_000_000_000,label='round17_P291_dense')
    model,variants,old=source_inputs(root);dest=stage(root)/'p2/dense';dest.mkdir(exist_ok=True)
    final=dest/'samples_complete.json';count=200000;nold=len(old['q']);total=nold+count
    specs={'q':(np.float64,(total,7)),'hard':(np.uint64,(total,WORDS)),
           'reserve':(np.uint64,(total,WORDS)),'valid':(np.uint8,(total,))}
    data={}
    for key,(kind,shape) in specs.items():
        p=dest/(key+'.npy');exists=p.exists()
        data[key]=np.lib.format.open_memmap(p,mode='r+' if exists else 'w+',dtype=kind,shape=shape)
        if not exists:data[key][:nold]=old[key]
    progress=load(dest/'progress.json') if (dest/'progress.json').exists() else {'new_samples':0}
    if not final.exists():
        # Only centers in the prior run's q_start-connected component are used.
        # New local proposals are never declared connected without run()'s full edge checks.
        reached=[]
        for mode in ('h','r0'):
            p=root/STUDY/'612_round16/p2/closure/G1'/('P291_'+mode)/'closure.npz'
            with np.load(p) as z:reached.extend(np.flatnonzero(z['reached']).tolist())
        centers=old['q'][np.unique(reached)];bounds=joint_limits(model.geom)
        for first in range(progress['new_samples'],count,1000):
            n=min(1000,count-first);rng=np.random.default_rng(62717000+first)
            scale=10**rng.uniform(-3.,-.65,n)
            proposed=np.clip(centers[rng.integers(len(centers),size=n)]+rng.normal(size=(n,7))*scale[:,None],bounds[:,0],bounds[:,1])
            h,r,v=model.requirements(proposed);sl=slice(nold+first,nold+first+n)
            for key,values in (('q',proposed),('hard',h),('reserve',r),('valid',v)):
                data[key][sl]=values;data[key].flush()
            progress=dict(new_samples=first+n,old_samples=nold,center_count=len(centers),
               seed_rule='62717000+chunk_start',method='Local Gaussian mixture around actual q_start-connected recorded PRM component; new samples still need full native node and1cm edge checks')
            save(dest/'progress.json',progress);print('new local samples',first+n,flush=True)
        save(final,dict(progress,total_samples=total))
    data['witness_size']=old['witness_size'];model.out=dest
    results=[run(model,data,'P291_dense_complete' if complete else 'P291_dense',variants['P291'],mode,max_iterations=160 if complete else 30) for mode in ((only_mode,) if only_mode else ('h','r0'))]
    save(dest/('summary_'+only_mode+'.json' if only_mode else 'summary_complete.json' if complete else 'summary.json'),dict(results=results,conclusion='path_found' if all(r['arrived'] for r in results) else 'still_uncertain',
        structural_certificate=False,new_samples=count,old_samples=nold))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--complete',action='store_true');p.add_argument('--mode',choices=['h','r0']);a=p.parse_args();dense(a.workspace,a.complete,a.mode)
