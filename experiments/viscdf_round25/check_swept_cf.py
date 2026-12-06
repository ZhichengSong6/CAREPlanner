"""Real causal-input equivalence and union-containment checks, offline only."""
import ctypes as ct
import numpy as np
from round25_common import *
from cf_methods import Model
from cf_tb1 import ordered_history
from cf_history import install
from types import SimpleNamespace

def run():
    build=json.loads((OUT/'TB_D2/CF/build.json').read_text());lib=ct.CDLL(build['file']);lib.tb3_error.restype=ct.c_char_p
    f=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
    lib.tb3_init.argtypes=[ct.c_char_p]*5;lib.tb3_forecast.argtypes=[f,f,ct.c_int64,ct.c_int64,i,f,ct.c_int,b,f,f]
    lib.tbd2_forecast.argtypes=[f,f,ct.c_int64,ct.c_int64,i,f,ct.c_int,b,f,i,ct.c_int,f]
    lib.tb3_velocity.argtypes=[f,i,f,ct.c_int,ct.c_int64,f]
    init=OUT/'TB_D2/CF/geometry_initialization.json';urdf=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf';mask=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'
    if lib.tb3_init(*[str(s).encode()for s in(init,sha(init),urdf,urdf,mask)]):raise RuntimeError(lib.tb3_error().decode())
    rows=[];old=Model('M-A');error=np.ascontiguousarray(np.full(7,.002));history=install(SimpleNamespace(ordered_history=ordered_history))
    for tag in('c632f0002e1retry2','c632f0015n1','c629exg014e1'):
        with np.load(R23/'CF'/tag/'bag_inputs.npz')as z:joint=z['joint'].copy();commands=z['commands'].copy();grids=z['grids'].copy();stamps=z['grid_stamp_ns'].copy()
        commands=commands[np.argsort(commands[:,0],kind='stable')];order=np.argsort(stamps,kind='stable');stamps=stamps[order];grids=grids[order]
        state=joint[(len(joint)-1)//2];decision=int(state[0])+1_000_000;issued=commands[commands[:,0]<=decision]
        ht,hv=history(issued[:,0],issued[:,1:],int(state[0]))
        q=np.ascontiguousarray(state[1:8]);dq=np.ascontiguousarray(state[8:15]);times=np.ascontiguousarray(ht,np.int64);v=np.ascontiguousarray(hv);grid=np.ascontiguousarray(grids[np.searchsorted(stamps,decision,side='right')-1],np.uint8)
        args=(q,dq,int(state[0]),decision,times,v,len(times),grid,error)
        expected=np.empty(23);single=np.empty(23);union=np.empty(23)
        # Direct old isolated geometry under identical external errors.
        if old.lib.tb3_forecast(*args,expected):old.failure()
        if lib.tbd2_forecast(*args,np.array([21_000_000],np.int64),1,single):raise RuntimeError(lib.tb3_error().decode())
        if not np.allclose(expected,single,rtol=0,atol=1e-12):raise RuntimeError('21ms singleton differs from original diagnostic geometry')
        if lib.tbd2_forecast(*args,np.array([0,21_000_000],np.int64),2,union):raise RuntimeError(lib.tb3_error().decode())
        if np.any(union[:2]>single[:2]+1e-12):raise RuntimeError('Delay union does not contain21ms singleton')
        before=np.empty(14);after=np.empty(14);restored=np.empty(23)
        if lib.tb3_velocity(dq,times,v,len(times),decision,before):raise RuntimeError(lib.tb3_error().decode())
        if lib.tbd2_forecast(*args,np.array([22_000_000],np.int64),1,restored)!=1:raise RuntimeError('Invalid diagnostic delay accepted')
        if lib.tb3_velocity(dq,times,v,len(times),decision,after)or not np.array_equal(before,after):raise RuntimeError('Failed call changed frozen21ms velocity envelope')
        if lib.tb3_forecast(*args,restored)or not np.array_equal(restored,single):raise RuntimeError('Failed call changed original predictor')
        rows.append(dict(tag=tag,maximum_singleton_difference=float(abs(single-expected).max()),union_contains_singleton=True,invalid_call_restores_parameters=True))
    save(OUT/'TB_D2/CF/adapter_checks.json',dict(passed=True,rows=rows,new_physical_trials=0,binary_sha256=sha(build['file']),production_headers_modified=False))
    print('Delay-family causal adapter checks3 PASS',flush=True)

if __name__=='__main__':
    with allocation('Round25 delay-family diagnostic adapter equivalence'):run()
