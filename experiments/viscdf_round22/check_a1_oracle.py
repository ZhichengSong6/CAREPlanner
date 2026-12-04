"""Independent FK and retained scalar-ray regression for the batched A1 oracle."""
import ctypes as ct
import ast
import hashlib
import shlex
import subprocess
import tempfile
from pathlib import Path
import sys
import numpy as np
import torch
from common import ROOT, WORKTREE, OUT, JOINTS, FRAMES, save, sha
from a1_oracle import Oracle, LO, HI


def run():
    oracle=Oracle();rng=np.random.default_rng(6220022)
    q=rng.uniform(oracle.limits[:,0],oracle.limits[:,1],(128,7))
    sys.path.insert(0,str(WORKTREE/'src/care_visibility_cdf/scripts'))
    from evaluate_direct_vs_projection_ascent import PinocchioFOVOracle
    reference=PinocchioFOVOracle(oracle.urdf,JOINTS,FRAMES,50,66,.2,.7,0.)
    heads,_=oracle.frames(q);qt=torch.tensor(q,dtype=torch.float64)
    max_error=0.
    for s,chain in enumerate(reference._chains(torch.device('cpu'),torch.float64)):
        actual=reference._fk_sensor_batch(chain,qt).numpy()
        max_error=max(max_error,float(np.max(abs(actual-heads[:,s]))))
    # Reference origin constants are binary32 in the frozen evaluator.
    assert max_error<2e-7,max_error
    # Audit helper use is offline only; no 612 runtime component is imported
    # into the F+ source or launch stack.
    archived=ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'
    sys.path.insert(0,str(archived));sys.path.insert(0,str(archived.parents[1]/'scripts'))
    native_source=archived/'round16_mesh_oracle.py'
    node=next(n for n in ast.parse(native_source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='native')
    context=dict(ct=ct,hashlib=hashlib,subprocess=subprocess,tempfile=tempfile,Path=Path,shlex=shlex,np=np,__file__=str(native_source))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(native_source),'exec'),context)
    legacy=context['native']();handles=[]
    import xml.etree.ElementTree as ET
    for link in oracle.xml.findall('link'):
        for visual in link.findall('visual'):
            mesh=visual.find('geometry/mesh');scale=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
            file=WORKTREE/'src/arm_description'/mesh.get('filename').split('package://arm_description/')[1]
            handles.append(legacy.mesh_load(str(file).encode(),scale))
    p=rng.uniform(LO,HI,(128,3));lab=oracle.labels(q,p);heads,body=oracle.frames(q)
    expected=np.zeros((len(q),8),bool)
    for row in range(len(q)):
        for s in range(8):
            if not lab['frustum'][row,s]:continue
            H=heads[row,s];v=(p[row]-H[:3,3])@H[:3,:3]
            pixels=np.ascontiguousarray((v[:2]/v[2])[None]);d=np.empty(1)
            for j in range(len(handles)):
                T=body[row,j];R=T[:3,:3].T
                transform=np.ascontiguousarray(np.column_stack((R@H[:3,:3],R@(H[:3,3]-T[:3,3]))))
                legacy.mesh_cast(handles[j],transform,pixels,1,.02,float(v[2])*(1.-1e-9),d)
                if np.isfinite(d[0]):expected[row,s]=True;break
    assert np.array_equal(expected,lab['self_blocked'])
    # Force hundreds of rays into actual frusta; uniform box sampling alone
    # exercises too few occlusions.
    qr=np.repeat(q[:32],8,axis=0);hr,_=oracle.frames(qr);sid=np.tile(np.arange(8),32)
    local=np.column_stack((rng.uniform(-.05,.05,256),rng.uniform(-.05,.05,256),rng.uniform(.05,.74,256)))
    H=hr[np.arange(256),sid];pr=H[:,:3,3]+np.einsum('nij,nj->ni',H[:,:3,:3],local)
    got=oracle.labels(qr,pr);hr,br=oracle.frames(qr);comparisons=0;blocked=0
    for row,s in enumerate(sid):
        H=hr[row,s];v=(pr[row]-H[:3,3])@H[:3,:3];pix=np.ascontiguousarray((v[:2]/v[2])[None]);d=np.empty(1);hit=False
        if not got['frustum'][row,s]:continue
        for j in range(len(handles)):
            T=br[row,j];R=T[:3,:3].T
            transform=np.ascontiguousarray(np.column_stack((R@H[:3,:3],R@(H[:3,3]-T[:3,3]))))
            legacy.mesh_cast(handles[j],transform,pix,1,.02,float(v[2])*(1.-1e-9),d)
            if np.isfinite(d[0]):hit=True;break
        assert hit==got['self_blocked'][row,s],(row,s,hit)
        comparisons+=1;blocked+=hit
    for handle in handles:legacy.mesh_free(handle)
    result=dict(passed=True,independent_fk_poses=128,max_transform_error=max_error,
                random_pair_heads=1024,directed_rays=comparisons,directed_occluded=blocked,
                legacy_scalar_ray_agreement=True,test_source_sha256=sha(__file__))
    save(OUT/'A1/oracle_selfcheck.json',result);print(result)


if __name__=='__main__':run()
