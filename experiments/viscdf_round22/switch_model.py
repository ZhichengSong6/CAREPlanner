"""Exact neural value/gradient OFF replay and learned-only search tripwire."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import numpy as np
import torch
from common import ROOT,WORKTREE,F0_SOURCE,OUT,SWITCHES,sha,save
sys.path.insert(0,str(WORKTREE/'src/care_visibility_cdf/scripts'))
from r1_visibility_model import load_r1_checkpoint


def run():
    for flag in SWITCHES:os.environ[flag]='false'
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    file=F0_SOURCE/'src/care_visibility_cdf/scripts/r1_visibility_model.py'
    spec=importlib.util.spec_from_file_location('frozen_r1_for_round22',file);frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
    checkpoint=ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
    old,_=frozen.load_r1_checkpoint(checkpoint,'cpu');new,_=load_r1_checkpoint(checkpoint,'cpu')
    a,b=old.full_model,new.full_model;z=np.load(OUT/'A1/D1/pairs.npz');inputs=np.c_[z['p'],z['q']].astype(np.float32)
    records=[]
    for start in range(0,len(inputs),256):
        x=torch.tensor(inputs[start:start+256],requires_grad=True);y=x.detach().clone().requires_grad_(True)
        av=a(x);bv=b(y);ag=torch.autograd.grad(av.sum(),x)[0];bg=torch.autograd.grad(bv.sum(),y)[0]
        equal=torch.equal(av,bv) and torch.equal(ag,bg)
        if not equal:raise RuntimeError('R1 OFF value/input-gradient mismatch')
        records.append(dict(start=start,count=len(x),values_bitwise_equal=True,input_gradients_bitwise_equal=True))
    # Remove ONLY newly gated calls from the F+ runtime AST, then compare the
    # complete original search implementation, including branch ordering.
    class Strip(ast.NodeTransformer):
        def visit_ImportFrom(self,node):return None if node.module=='viscdf_only_search' else node
        def visit_If(self,node):
            if isinstance(node.test,ast.Call) and isinstance(node.test.func,ast.Name) and node.test.func.id=='enabled':return None
            return self.generic_visit(node)
    rel='src/care_visibility_cdf/scripts/per_sensor_visibility_runtime.py'
    aa=ast.parse((F0_SOURCE/rel).read_text());bb=Strip().visit(ast.parse((WORKTREE/rel).read_text()))
    same=ast.dump(aa,include_attributes=False)==ast.dump(bb,include_attributes=False)
    if not same:raise RuntimeError('Unrelated modifications in frozen search implementation')
    save(OUT/'switch_off/neural_and_search.json',dict(passed=True,pairs=len(inputs),rows=records,checkpoint_sha256=sha(checkpoint),
        original_search_ast_identical_after_disabled_hooks_removed=same,default_audit_attached=hasattr(b,'_query_audit')))
    from viscdf_query_audit import attach
    audit_dir=OUT/'audit_logger_test'/str(os.getpid());os.environ['CARE_VISCDF_AUDIT_DIR']=str(audit_dir);os.environ['CARE_VISCDF_AUDIT_LOG']='true';attach(b)
    for mode in ('full','union','sensor','sensors'):
        x=torch.tensor(inputs[:64],requires_grad=True);y=x.detach().clone().requires_grad_(True)
        call=lambda m,z:m(z) if mode=='full' else m.forward_union(z) if mode=='union' else m.forward_sensor(z,3) if mode=='sensor' else m.forward_sensors(z)
        av=call(a,x);bv=call(b,y)
        if not torch.equal(av,bv) or not torch.equal(torch.autograd.grad(av.sum(),x)[0],torch.autograd.grad(bv.sum(),y)[0]):
            raise RuntimeError('Audit-only logger changed values/gradients')
    b._query_audit.selected(b,'offline_logger_test','offline',z['q'][0],z['p'][:3],3)
    os.environ['CARE_VISCDF_AUDIT_LOG']='false'
    save(OUT/'audit_logger_test/assessment.json',dict(passed=True,model_queries=5,selected_pose_records=1,
        unchanged_values_and_input_gradients=True,log_directory=str(audit_dir)))
    # New mode must not reach ANY optical geometry/ray function, including
    # fallback/compatibility helpers called by the inherited acquisition node.
    from a1_oracle import Oracle
    from a1_gradient import make_runtime
    import per_sensor_visibility_runtime as module
    runtime,full=make_runtime(Oracle());os.environ['CARE_VISCDF_ONLY_VIEW_SEARCH']='true'
    called=[]
    def forbid(*args,**kwargs):called.append(True);raise RuntimeError('Online optical oracle used in VisCDF-only mode')
    originals={name:getattr(module,name) for name in ['sensor_margin','fk_transform','raycast_self_occlusion','raycast_self_occlusion_many']}
    for name in originals:setattr(module,name,forbid)
    rows=[]
    try:
        for i in np.linspace(0,len(z['q'])-1,32,dtype=int):
            result=runtime.generate(z['p'][i:i+1],z['q'][i],branch_seed_row=z['q'][i])
            rows.append(dict(index=int(i),accepted=result['accepted'],selected_sensor=result['selected_sensor_id'],
                attempts=len(result['attempts']),ray_queries=result['config']['ray_queries']))
            runtime._candidate_geometry(z['p'][i:i+1],z['q'][i],0)
            runtime._approach_order_geometry(z['p'][i:i+1],z['q'][i],0)
            runtime._fov_objective(z['p'][i:i+1],z['q'][i],0)
    finally:
        for name,value in originals.items():setattr(module,name,value)
        os.environ['CARE_VISCDF_ONLY_VIEW_SEARCH']='false'
    if called:raise RuntimeError('Search optical tripwire fired')
    save(OUT/'switch_off/learned_only_search.json',dict(passed=True,queries=len(rows),optical_oracle_calls=0,rows=rows,
        models_retrained=False,independent_switch='CARE_VISCDF_ONLY_VIEW_SEARCH'))
    print('R1 OFF exact values/gradients',len(inputs),'learned-only optical calls',len(called),flush=True)


if __name__=='__main__':run()
