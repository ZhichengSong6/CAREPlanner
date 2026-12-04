"""Offline attribution on immutable round22 D1/D2; models are not modified."""
import csv
import json
import math
import os
from pathlib import Path
import numpy as np
from common import ROOT, WORKTREE, OUT, OLD, FRAMES, sha, save
from a1_oracle import Oracle

HEADS=['union']+['S'+str(i) for i in range(8)]
LEVELS=['O1','O1d','O1f','O2','O3']

def stats(pred,truth):
    tp=int(np.count_nonzero(pred&truth));fp=int(np.count_nonzero(pred&~truth));fn=int(np.count_nonzero(~pred&truth))
    return dict(n=len(pred),visible=int(truth.sum()),tp=tp,fp=fp,fn=fn,
                agreement=float(np.mean(pred==truth)),
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None)

def union(a):return np.column_stack((a.any(axis=1),a))

def write_csv(path,rows):
    with Path(path).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def run():
    os.environ['OMP_NUM_THREADS']='2'
    oracle=Oracle();folder=OUT/'A1prime';folder.mkdir(parents=True,exist_ok=True)
    metrics=[];errors=[];thresholds=[];prevalence=[]
    for name in ('D1','D2'):
        source=OLD/'A1'/name/'pairs.npz'
        with np.load(source) as f:r={k:f[k] for k in f.files}
        target=folder/name;target.mkdir(exist_ok=True)
        depth=[]
        for start in range(0,len(r['q']),1024):
            q=r['q'][start:start+1024];p=r['p'][start:start+1024]
            frames,_=oracle.frames(q)
            local=np.einsum('nsji,nsj->nsi',frames[:,:,:3,:3],p[:,None]-frames[:,:,:3,3])
            x,y,z=np.moveaxis(local,-1,0)
            depth.append((abs(x)<=z*math.tan(math.radians(25)))&
                         (abs(y)<=z*math.tan(math.radians(33)))&(z>=.02)&(z<=.75))
        o1d=np.concatenate(depth)
        # The retained frustum is before occlusion, so this is exactly O1f.
        labels={k:union(v) for k,v in dict(O1=r['O1'],O1d=o1d,O1f=r['frustum'],O2=r['O2'],O3=r['O3']).items()}
        np.savez_compressed(target/'additional_labels.npz',O1d=o1d,O1f=r['frustum'])
        pred=r['prediction']>=0;changed=np.stack([labels[b]!=labels[a] for a,b in zip(LEVELS[:-1],LEVELS[1:])],axis=2)
        for h,head in enumerate(HEADS):
            for level in LEVELS:
                metrics.append(dict(dataset=name,model='V1',head=head,oracle=level,**stats(pred[:,h],labels[level][:,h])))
                if h==0:
                    metrics.append(dict(dataset=name,model='V0',head=head,oracle=level,**stats(r['old_prediction']>=0,labels[level][:,0])))
            for polarity,mask in [('false_visible',pred[:,h]&~labels['O3'][:,h]),('missed_visible',~pred[:,h]&labels['O3'][:,h])]:
                left=mask.copy();total=int(left.sum())
                categories={}
                learning=left&(pred[:,h]!=labels['O1'][:,h]);categories['learning']=int(learning.sum());left&=~learning
                multi=left&(changed[:,h].sum(axis=1)>1);categories['multiple_steps']=int(multi.sum());left&=~multi
                for i,reason in enumerate(['depth','FOV_shape','self_occlusion','scene_occlusion']):
                    selected=left&changed[:,h,i];categories[reason]=int(selected.sum());left&=~selected
                categories['numerical_residual']=int(left.sum())
                assert sum(categories.values())==total
                errors.append(dict(dataset=name,head=head,kind=polarity,total=total,**categories,
                    residual_fraction=categories['numerical_residual']/total if total else 0.))
            if h in (1,2):
                prevalence.append(dict(dataset=name,head=head,O1_visible=int(labels['O1'][:,h].sum()),
                                       pairs=len(pred),O1_prevalence=float(labels['O1'][:,h].mean())))
                if name=='D2':
                    for threshold in np.linspace(-.1,.1,21):
                        for level in ('O1','O2','O3'):
                            thresholds.append(dict(head=head,threshold=round(float(threshold),2),oracle=level,
                                **stats(r['prediction'][:,h]>=threshold,labels[level][:,h])))
        save(target/'receipt.json',dict(source=str(source),source_sha256=sha(source),pairs=len(pred),
            extra_labels_sha256=sha(target/'additional_labels.npz'),
            retained_labels_reused=['O1','O2','O3','frustum'],
            error_priority='For V1/O3 mismatches: learning first; otherwise multiple changed steps, otherwise the single changed step. Numerical residual explicit.'))
        print(name,len(pred),'complete',flush=True)
    write_csv(folder/'metrics.csv',metrics);write_csv(folder/'error_attribution.csv',errors)
    write_csv(folder/'S0_S1_thresholds.csv',thresholds);write_csv(folder/'S0_S1_prevalence.csv',prevalence)
    transforms=oracle.transforms(np.zeros((1,7)))
    mounts=[]
    for i,frame in enumerate(FRAMES):
        j=oracle.parents[frame]
        mounts.append(dict(head='S'+str(i),frame=frame,parent=j.find('parent').get('link'),
            xyz=j.find('origin').get('xyz'),rpy=j.find('origin').get('rpy'),
            optical_z_axis_at_q0=transforms[frame][0,:3,2].tolist(),
            position_at_q0=transforms[frame][0,:3,3].tolist()))
    save(folder/'summary.json',dict(metrics=metrics,error_attribution=errors,thresholds=thresholds,
        prevalence=prevalence,mounts=mounts,oracle=oracle.receipt(),
        threshold_step=.01,models_unchanged=True,
        max_residual_fraction=max(v['residual_fraction'] for v in errors)))

if __name__=='__main__':run()
