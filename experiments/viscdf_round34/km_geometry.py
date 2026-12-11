"""Build and compare an exact empty-UNKNOWN fast path for the diagnostic observer."""

import ctypes as ct
import json
from pathlib import Path
import time
import types

import numpy as np

from common34 import OUT, ROOT, STUDY, TMP, WORKTREE, read, save, sha

FROZEN=ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so'
RECEIPT=OUT/'DA/KM_observer_geometry.json'


def compile_geometry():
    tools=WORKTREE/'experiments/viscdf_round22'
    original=tools/'window_geometry.cpp'
    source=original.read_text()
    declaration='    std::set<int> excluded(mask,mask+nm);'
    search='      for(double radius:{.025,.05,.1,.2,.4,1.,4.}){'
    if source.count(declaration)!=1 or source.count(search)!=1:
        raise RuntimeError('Unexpected frozen observer geometry implementation')
    source=source.replace(declaration,declaration+'''
    bool has_unknown=false;
    for(int k=0;k<38*38*23;++k){
      if(states[k]==0 && !excluded.count(k)){has_unknown=true;break;}
    }''',1)
    source=source.replace(search,'''      if(!has_unknown){out[i]=best;ids[i]=cell;links[i]=link;continue;}
'''+search,1)
    scratch=TMP/'KM_observer'
    scratch.mkdir(parents=True,exist_ok=True)
    generated=scratch/'window_geometry.cpp'
    generated.write_text(source)
    builder=(tools/'build_native.py').read_text()
    anchor="source=(WORKTREE/'experiments/viscdf_round22'/unit) if offline else"
    if builder.count(anchor)!=1 or builder.count('str(source.relative_to(WORKTREE))')!=1:
        raise RuntimeError('Unexpected native compile recipe')
    builder=builder.replace('from common import ROOT, WORKTREE, OUT, sha, save',
                            'from common34 import ROOT, WORKTREE, OUT, sha, save',1)
    builder=builder.replace("base=(ROOT/'build'/pkg) if target=='care_velocity_controller' else runtime/'build'/pkg",
                            "base=ROOT/'build'/pkg",1)
    builder=builder.replace(anchor,'source=GENERATED if offline else',1)
    builder=builder.replace('str(source.relative_to(WORKTREE))','str(source)',1)
    legacy=types.ModuleType('round34_observer_build')
    exec(compile(builder,str(tools/'build_native.py'),'exec'),legacy.__dict__)
    legacy.ROOT,legacy.OUT,legacy.WORKTREE,legacy.FOLDER=ROOT,OUT/'DA/KM_observer_build',WORKTREE,scratch
    legacy.GENERATED=generated
    legacy.sha,legacy.save=sha,save
    meta=legacy.build('window_geometry')
    return Path(meta['file']),generated,original


def library(path,urdf):
    lib=ct.CDLL(str(path))
    f64=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    u8=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
    i32=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    lib.wg_init.argtypes=[ct.c_char_p]
    lib.wg_batch.argtypes=[f64,ct.c_int,u8,i32,ct.c_int,f64,i32,i32]
    if lib.wg_init(str(urdf).encode()):
        raise RuntimeError('Observer geometry could not load the frozen URDF')
    return lib


def evaluate(lib,q,states,mask):
    distance=np.empty(len(q),np.float64)
    cell=np.empty(len(q),np.int32)
    link=np.empty_like(cell)
    began=time.perf_counter()
    rc=lib.wg_batch(q,len(q),states,mask,len(mask),distance,cell,link)
    return rc,(distance,cell,link),time.perf_counter()-began


def qualify(path,generated,original):
    failed=OUT/'windows/c642r34rhk019e1retry1'
    wire=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')])
    physics=np.memmap(failed/'physics.bin',dtype=wire,mode='r')
    raw=physics['states'].reshape(-1,14)[:,:7]
    q=np.ascontiguousarray(raw[np.linspace(0,len(raw)-1,1024,dtype=int)])
    p=read(failed/'prepared.json')
    urdf=Path(p['folder'])/'baseline/fixed/runtime/src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
    mask=np.array([np.ravel_multi_index(v['index'],(38,38,23)) for v in read(
        STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json')['voxels']],np.int32)
    truth=np.fromfile(failed/'km_initial_lattice.bin',np.uint8)
    masked=truth.copy();masked[mask]=0
    unknown=masked.copy();unknown[15000:15100]=0
    sparse=truth.copy();sparse[0]=0
    implementations=(library(FROZEN,urdf),library(path,urdf))
    rows=[]
    for name,states in [('exact_known_map',truth),('only_masked_unknown',masked),
                        ('mixed_nonempty_unknown',unknown),('one_unmasked_unknown',sparse)]:
        cmp,changed=(evaluate(lib,q,states,mask) for lib in implementations)
        if cmp[0] or changed[0] or any(a.tobytes()!=b.tobytes() for a,b in zip(cmp[1],changed[1])):
            raise RuntimeError('Observer numerical mismatch '+name)
        rows.append(dict(case=name,poses=len(q),distance_cell_link_bytes_identical=True,
                         frozen_wall_s=cmp[2],candidate_wall_s=changed[2]))
    save(RECEIPT,dict(qualified=True,file=str(path),sha256=sha(path),frozen_sha256=sha(FROZEN),
         native_source_sha256=sha(original),diagnostic_source_sha256=sha(generated),
         data_sha256=sha(failed/'physics.bin'),tests=rows,wall_ns=time.time_ns(),
         scope='External diagnostic observer only. FK and all nonempty closest-point operations unchanged. Empty post-mask UNKNOWN produces the original +inf,-1,-1. No change to h, contact, continuation, 200 ms freshness, or native production guards.'))
    print(json.dumps(rows),flush=True)


if __name__=='__main__':
    qualify(*compile_geometry())
