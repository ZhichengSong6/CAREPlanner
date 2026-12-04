"""Matched random-direction control and V0 target-sensor comparator, offline."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from common import ROOT, WORKTREE, OLD, OUT, sha, save
from a1_oracle import Oracle
from exclusive_compute import allocation
sys.path.insert(0,str(WORKTREE/'src/care_visibility_cdf/scripts'))
from r1_visibility_model import load_r1_checkpoint
from per_sensor_visibility_runtime import PerSensorVisibilityRuntime
from evaluate_direct_vs_projection_ascent import build_model_from_checkpoint

class RepeatScalar(torch.nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,x):return self.model(x).reshape(-1,1).expand(-1,8)

def result(oracle,q,p,head):
    q=np.asarray(q);labels=oracle.labels(q,np.repeat(np.asarray(p)[None],len(q),axis=0))
    length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    answer={}
    for level in ('O2','O3'):
        visible=labels[level].any(axis=1) if head==0 else labels[level][:,head-1]
        hit=np.flatnonzero(visible)
        answer[level]=dict(initially_visible=bool(visible[0]),success=bool(len(hit)),
            joint_path_rad=float(length[hit[0]]) if len(hit) else None)
    return answer

def run():
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    os.environ['CARE_VISIBILITY_BACKEND']='r1';os.environ['CARE_VISCDF_AUDIT_LOG']='false'
    folder=OUT/'A1prime';folder.mkdir(exist_ok=True)
    oracle=Oracle();checkpoint=ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
    view,meta=load_r1_checkpoint(checkpoint,'cpu')
    runtime=PerSensorVisibilityRuntime(str(checkpoint),str(oracle.urdf),
        str(WORKTREE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
        torch.device('cpu'),oracle.limits[:,0],oracle.limits[:,1],r1_bundle=(view,meta))
    oldpath=ROOT/'src/care_visibility_cdf/checkpoints/exp1_yiming_k500_fov_signed/final.pt'
    old=build_model_from_checkpoint(torch.load(oldpath,map_location='cpu',weights_only=False),torch.device('cpu'))[0].eval().requires_grad_(False)
    source=[dict(json.loads(line),model='V1',method='gradient') for line in (OLD/'A1/gradient_rows.jsonl').read_text().splitlines()]
    source += [dict(json.loads(line),model='V0',method='gradient') for line in (OLD/'A1/old_gradient_rows.jsonl').read_text().splitlines()]
    existing={}
    dest=folder/'V0_targeted_rows.jsonl'
    if dest.exists():
        existing={r['head']:{} for r in source}
        for line in dest.read_text().splitlines():
            r=json.loads(line);existing.setdefault(r['head'],{})[r['source_index']]=r
    runtime.model=RepeatScalar(old)
    targeted=[]
    for r in source:
        if r['model']!='V1' or r['head']==0:continue
        h=r['head'];index=r['source_index']
        if index in existing.get(h,{}):targeted.append(existing[h][index]);continue
        q0=np.asarray(r['q'][0]);p=np.asarray(r['p'])
        answer=runtime._optimize_branch(torch.tensor(p[None],dtype=torch.float32),
            torch.tensor(q0[None],dtype=torch.float32),h-1,geometry_guided=False)
        path=[q0.tolist()]+[x['q'] for x in answer['projection_history'][1:]]
        if answer['root_found']:path.append(answer['q_zero'])
        path += [x['q'] for x in answer['ascent_history']]
        row=dict(model='V0',method='gradient',head=h,source_index=index,p=p.tolist(),q=path,
            moves=len(path)-1,path_rad=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),
            score='Scalar union objective restricted to target sensor joint mask; V0 has no per-sensor head',
            **result(oracle,path,p,h))
        with dest.open('a') as f:f.write(json.dumps(row)+'\n')
        targeted.append(row)
        if len(targeted)%100==0:print('V0 targeted',len(targeted),'/2000',flush=True)
    source+=targeted
    random_rows=[];random_dest=folder/'random_rows.jsonl';existing_random={}
    if random_dest.exists():
        for line in random_dest.read_text().splitlines():
            r=json.loads(line);existing_random[(r['model'],r['head'],r['source_index'])]=r
    for r in source:
        key=(r['model'],r['head'],r['source_index'])
        if key in existing_random:random_rows.append(existing_random[key]);continue
        h=r['head'];rng=np.random.default_rng(2026120423000+int(r['source_index'])*31+h)
        path=[np.asarray(r['q'][0])];schedule=np.linalg.norm(np.diff(r['q'],axis=0),axis=1)
        mask=np.ones(7) if h==0 else runtime.sensor_masks_np[h-1]
        for step in schedule:
            direction=rng.normal(size=7)*mask;norm=np.linalg.norm(direction)
            candidate=np.clip(path[-1]+float(step)*direction/max(norm,1e-30),oracle.limits[:,0],oracle.limits[:,1])
            path.append(candidate)
        q=np.asarray(path)
        row=dict(model=r['model'],method='random',head=h,source_index=r['source_index'],
            moves=len(path)-1,path_rad=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()),
            step_schedule_rad=schedule.tolist(),q=q.tolist(),p=r['p'],**result(oracle,q,r['p'],h))
        with random_dest.open('a') as f:f.write(json.dumps(row)+'\n')
        random_rows.append(row)
        if len(random_rows)%250==0:print('random controls',len(random_rows),'/8000',flush=True)
    summary=[]
    for model in ('V0','V1'):
        for method in ('gradient','random'):
            for h in range(9):
                rows=[r for r in source+random_rows if r['model']==model and r['method']==method and r['head']==h]
                for level in ('O2','O3'):
                    eligible=[r for r in rows if not r[level]['initially_visible']]
                    hits=[r[level]['joint_path_rad'] for r in eligible if r[level]['success']]
                    summary.append(dict(model=model,method=method,head='union' if not h else 'S'+str(h-1),oracle=level,
                        starts=len(eligible),successes=len(hits),success_rate=len(hits)/len(eligible),
                        success_path_p50_rad=float(np.median(hits)) if hits else None,
                        total_path_p50_rad=float(np.median([r['path_rad'] for r in eligible]))))
    save(folder/'gradient_controls.json',dict(rows=summary,K=30,
        random_control='Same starting pair, joint mask, number of moves and pre-clamp step norm schedule as paired gradient run; random Gaussian unit direction; clipping to same joint limits. Root probes do not count as physical moves.',
        V0_targeted_limit='V0 has no sensor heads. The scalar union objective is restricted to the nominated sensor joint mask and evaluated against that sensor, explicitly a comparator, not a fabricated V0 head.',
        seed_definition='2026120423000 + source_index*31 + head',V0_sha256=sha(oldpath),V1_sha256=sha(checkpoint)))

if __name__=='__main__':
    with allocation('A1prime'):run()
