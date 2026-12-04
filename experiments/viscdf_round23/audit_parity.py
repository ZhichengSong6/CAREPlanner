"""Frozen F0 vs OFF/audit-only V1 on D1; not a substitute for window RP."""
import ast
import importlib.util
import os
import sys
import time
import numpy as np
import torch
from common import ROOT, WORKTREE, F0_SOURCE, OUT, OLD, SWITCHES, sha, save
from exclusive_compute import allocation
sys.path.insert(0,str(WORKTREE/'src/care_visibility_cdf/scripts'))
from r1_visibility_model import load_r1_checkpoint
from viscdf_query_audit import attach

def run():
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    for flag in SWITCHES:os.environ[flag]='false'
    file=F0_SOURCE/'src/care_visibility_cdf/scripts/r1_visibility_model.py'
    spec=importlib.util.spec_from_file_location('round23_frozen_model',file)
    frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
    checkpoint=ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
    a=frozen.load_r1_checkpoint(checkpoint,'cpu')[0].full_model
    b=load_r1_checkpoint(checkpoint,'cpu')[0].full_model
    with np.load(OLD/'A1/D1/pairs.npz') as data:
        inputs=np.c_[data['p'],data['q']].astype(np.float32);q=data['q'][0];points=data['p'][:3]
    folder=OUT/'checks/model_audit_parity';folder.mkdir(parents=True,exist_ok=True)
    modes=[]
    for mode in ('a_off','b_logging'):
        if mode=='b_logging':
            raw=folder/('raw_'+str(time.time_ns()))
            os.environ['CARE_VISCDF_AUDIT_LOG']='true';os.environ['CARE_VISCDF_AUDIT_DIR']=str(raw);attach(b)
        count=0;time_rows=[]
        for start in range(0,len(inputs),256):
            x=torch.tensor(inputs[start:start+256],requires_grad=True);y=x.detach().clone().requires_grad_(True)
            began=time.perf_counter_ns();av=a(x);ag=torch.autograd.grad(av.sum(),x)[0];at=time.perf_counter_ns()-began
            began=time.perf_counter_ns();bv=b(y);bg=torch.autograd.grad(bv.sum(),y)[0];bt=time.perf_counter_ns()-began
            if not torch.equal(av,bv) or not torch.equal(ag,bg):raise RuntimeError('Value/input-gradient mismatch '+mode)
            count+=len(x);time_rows.append([at,bt])
        modes.append(dict(mode=mode,pairs=count,scalar_outputs=count*9,values_bitwise_different=0,input_gradient_entries_different=0))
        np.save(folder/(mode+'_time_ns.npy'),np.asarray(time_rows,dtype=np.uint64))
    b._query_audit.selected(b,'round23_metadata_probe','offline_region',q,points,0,
        joint_mask=np.array([1,1,0,0,0,0,0]),analytical_filters=dict(accepted=True,diagnostic_nan=float('nan'),attempts=[dict(sensor=0,los_valid=True)]))
    import json
    selected=[json.loads(s) for s in next(raw.glob('selected_*.jsonl')).read_text().splitlines()]
    if selected[0]['q_vis_joint_mask']!=[1,1,0,0,0,0,0] or selected[0]['analytical_filters']['diagnostic_nan'] is not None:
        raise RuntimeError('Lost selected-pose audit metadata')
    save(folder/'assessment.json',dict(passed=True,modes=modes,checkpoint_sha256=sha(checkpoint),
        selected_metadata_records=len(selected),decisions_changed=False,
        scope='Fixed retained D1 inputs, all9 outputs and input gradients, both log settings. Missing historical native window payloads are not reconstructed or claimed verified.'))
    print('model audit parity',modes,flush=True)

if __name__=='__main__':
    with allocation('A1prime_audit_parity'):run()
