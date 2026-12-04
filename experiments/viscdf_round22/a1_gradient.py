"""Measure unchanged F0 projection/root/ascent and archived local-direction cost."""
import argparse
import ast
import math
import os
import sys
import time
import types
from pathlib import Path
import numpy as np
import torch
from common import ROOT, WORKTREE, OUT, sha, save
from a1_oracle import Oracle
sys.path.insert(0,str(WORKTREE/'src/care_visibility_cdf/scripts'))
from r1_visibility_model import load_r1_checkpoint, HierarchicalUnionView
from per_sensor_visibility_runtime import PerSensorVisibilityRuntime, _validate_sensor_output


def extract_method(path, name, namespace):
    tree=ast.parse(path.read_text())
    node=next(n for c in tree.body if isinstance(c,ast.ClassDef) for n in c.body
              if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[name]


class UnionBranches(torch.nn.Module):
    def __init__(self,full):super().__init__();self.full=full
    def forward(self,x):return self.full.forward_union(x)[:,None].expand(-1,8)


def make_runtime(oracle):
    checkpoint=ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
    view,meta=load_r1_checkpoint(checkpoint,'cpu')
    runtime=PerSensorVisibilityRuntime(str(checkpoint),str(oracle.urdf),
        str(WORKTREE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),
        torch.device('cpu'),oracle.limits[:,0],oracle.limits[:,1],r1_bundle=(view,meta))
    return runtime,view.full_model


def gradients(oracle,runtime,full,data,heads=range(9),label='R1'):
    rng=np.random.default_rng(6222003);records=[]
    dest=OUT/'A1'/('gradient_rows.jsonl' if label=='R1' else 'old_gradient_rows.jsonl')
    existing={}
    if dest.exists():
        for line in dest.read_text().splitlines():
            row=__import__('json').loads(line);existing[(row['head'],row['source_index'])]=row
    original_model=runtime.model;original_mask=runtime.sensor_masks
    for head in heads:
        truth=data['O2'].any(axis=1) if head==0 else data['O2'][:,head-1]
        candidates=np.flatnonzero(~truth)
        count=2000 if head==0 else 250
        selected=rng.choice(candidates,count,replace=False)
        runtime.model=UnionBranches(full) if head==0 else original_model
        runtime.sensor_masks=torch.ones_like(original_mask) if head==0 else original_mask
        for i,index in enumerate(selected):
            key=(head,int(index))
            if key in existing:records.append(existing[key]);continue
            q=data['q'][index];p=data['p'][index];points=torch.tensor(p[None],dtype=torch.float32)
            began=time.perf_counter_ns()
            answer=runtime._optimize_branch(points,torch.tensor(q[None],dtype=torch.float32),max(0,head-1),geometry_guided=False)
            elapsed=(time.perf_counter_ns()-began)/1e6
            # Bisection probes locate a root but are not a sequence of moves.
            # Follow actual projection iterates, selected q_zero, then ascent.
            path=[q.tolist()]+[r['q'] for r in answer['projection_history'][1:]]
            if answer['root_found']:path.append(answer['q_zero'])
            path += [r['q'] for r in answer['ascent_history']]
            path=np.asarray(path);assert np.all(path>=oracle.limits[:,0]-1e-6) and np.all(path<=oracle.limits[:,1]+1e-6)
            labels=oracle.labels(path,np.repeat(p[None],len(path),axis=0))
            length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
            row=dict(head=head,source_index=int(index),source_dataset='D2',moves=len(path)-1,
                     projection_evaluations=len(answer['projection_history'])-1,
                     root_probes=len(answer['root_history']),ascent_evaluations=len(answer['ascent_history']),
                     computation_ms=elapsed,path_rad=float(length[-1]),q=path.tolist(),p=p.tolist(),
                     selected_candidate=answer['q_candidate'],mode=answer['solution_mode'])
            for oname in ('O2','O3'):
                visible=labels[oname].any(axis=1) if head==0 else labels[oname][:,head-1]
                hit=np.flatnonzero(visible)
                row[oname]=dict(initially_visible=bool(visible[0]),success=bool(len(hit)),
                               first_move=None if not len(hit) else int(hit[0]),
                               joint_path_rad=None if not len(hit) else float(length[hit[0]]))
            with dest.open('a') as f:f.write(__import__('json').dumps(row)+'\n')
            records.append(row)
            if i%100==0:print('F0 gradient head',head,i,'/',count,flush=True)
    runtime.model=original_model;runtime.sensor_masks=original_mask
    summaries=[]
    for head in heads:
        rows=[r for r in records if r['head']==head]
        for oname in ('O2','O3'):
            # O2 and O3 initial invisibility cohorts are explicitly separated.
            eligible=[r for r in rows if not r[oname]['initially_visible']]
            hit=[r[oname]['joint_path_rad'] for r in eligible if r[oname]['success']]
            summaries.append(dict(head='union' if head==0 else 'S'+str(head-1),oracle=oname,
                starts=len(eligible),successes=len(hit),success_rate=len(hit)/len(eligible),
                success_joint_path_p50_rad=None if not hit else float(np.median(hit)),
                success_joint_path_p99_rad=None if not hit else float(np.percentile(hit,99)),
                total_attempt_path_p50_rad=float(np.median([r['path_rad'] for r in eligible]))))
    summary=OUT/'A1'/('gradient_summary.json' if label=='R1' else 'old_gradient_summary.json')
    save(summary,dict(model=label,rows=summaries,K=30,
        K_definition='At most10 projection updates +12 root bisection probes +8 fallback ascent updates. Root probes are not added to traveled joint length.',
        method='Unchanged F0 PerSensorVisibilityRuntime._optimize_branch; no geometry guidance, final O2/O3 computed offline. Union uses the same scalar algorithm with all7 joints.',
        source_sha256=sha(WORKTREE/'src/care_visibility_cdf/scripts/per_sensor_visibility_runtime.py'),
        total_starts=len(records),max_observed_moves=max(r['moves'] for r in records)))


def local_timing(oracle,runtime,full,data,repeats=256):
    archived=ROOT/'.worktrees/online-planner-612/src/care_visibility_cdf/scripts'
    ns=dict(np=np,torch=torch,time=time,os=os,_validate_sensor_output=_validate_sensor_output)
    rank=extract_method(archived/'per_sensor_visibility_runtime.py','rank_local_branches',ns)
    runtime.rank_local_branches=types.MethodType(rank,runtime)
    local=extract_method(archived/'vbc_deadline_waypoint_rolling_impl.py','_local_r1_view',ns)
    pointvalues=extract_method(WORKTREE/'src/care_visibility_cdf/scripts/vbc_deadline_waypoint_rolling_impl.py','_per_point_values',ns)
    node=types.SimpleNamespace(_per_sensor_runtime=runtime,model=HierarchicalUnionView(full))
    node._clamp=runtime._clamp;node._per_point_values=types.MethodType(pointvalues,node)
    measurements=[];rng=np.random.default_rng(6222013)
    # Batch size and active-point count materially affect this routine; report
    # both single-cell and six-cell active regions, not a renamed forward pass.
    for active in (1,6):
        elapsed=[];stages={};none=0
        for i in range(repeats+20):
            index=int(rng.integers(len(data['q'])));q=torch.tensor(data['q'][index:index+1],dtype=torch.float32)
            # Six cell centers are a fixed recorded D1-style active region.
            ids=[19673,20601,21409,21431,21432,21476]
            from a1_oracle import LO,RES,MAP_SHAPE
            p=data['p'][index:index+1] if active==1 else LO+np.stack(np.unravel_index(ids,MAP_SHAPE),axis=1)*RES
            points=torch.tensor(p,dtype=torch.float32);began=time.perf_counter_ns();answer=local(node,points,q)
            total=(time.perf_counter_ns()-began)/1e6
            if i<20:continue
            elapsed.append(total)
            if answer is None:none+=1;continue
            for key,value in answer['per_sensor_hybrid']['stage_ms'].items():stages.setdefault(key,[]).append(value)
        measurements.append(dict(active_points=active,repeats=repeats,no_direction=none,p50_ms=float(np.median(elapsed)),
            p99_ms=float(np.percentile(elapsed,99)),max_ms=max(elapsed),
            stages={k:dict(p50_ms=float(np.median(v)),p99_ms=float(np.percentile(v,99))) for k,v in stages.items()}))
    save(OUT/'A1/local_r1_direction_latency.json',dict(measurements=measurements,threads=torch.get_num_threads(),
         source_sha256={str(p):sha(archived/p) for p in ['per_sensor_visibility_runtime.py','vbc_deadline_waypoint_rolling_impl.py']},
         scope='Exact archived local_r1_direction method extracted for offline timing only. No612 component is transplanted into F+; F0 uses its original proposer.',
         models_frozen=True));print('local direction latency',measurements,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--timing-only',action='store_true');p.add_argument('--old-only',action='store_true');a=p.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(2);os.environ['CARE_VISIBILITY_BACKEND']='r1'
    oracle=Oracle();runtime,full=make_runtime(oracle)
    with np.load(OUT/'A1/D2/pairs.npz') as z:data={k:z[k].copy() for k in ('q','p','O2','O3')}
    if a.old_only:
        from evaluate_direct_vs_projection_ascent import build_model_from_checkpoint
        oldpath=ROOT/'src/care_visibility_cdf/checkpoints/exp1_yiming_k500_fov_signed/final.pt'
        old,_=build_model_from_checkpoint(torch.load(oldpath,map_location='cpu',weights_only=False),torch.device('cpu'))
        old.requires_grad_(False)
        old.forward_union=lambda x:old(x).reshape(-1)
        gradients(oracle,runtime,old,data,heads=[0],label='old_scalar')
    else:
        if not a.timing_only:gradients(oracle,runtime,full,data)
        local_timing(oracle,runtime,full,data)
