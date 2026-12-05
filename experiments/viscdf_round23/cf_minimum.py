"""Offline numerical CF minima, supplementing the common continuous h proof.

The common stop predictor is unchanged. A material-motion Lipschitz bound
prunes1ms nodes that cannot improve the window minimum by1micrometre. This
reports a numerical1ms minimum, not an uncapped continuous-clearance proof.
"""
import ctypes as ct
import hashlib
import json
import sys
import numpy as np
from round23_common import ROOT,OUT,F0_SOURCE,STUDY,save,sha
from cf_tb1 import NEW,XG,WINDOWS,context,ordered_history,NewInputs
from tb1_materials import LINKS
from tb1_motion import Motion


class Geometry:
    def __init__(self):
        self.lib=ct.CDLL(str(ROOT/'.runtime_tmp/viscdf_round23/TB1_native/window_geometry.so'))
        self.lib.wg_error.restype=ct.c_char_p
        d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
        self.lib.wg_init.argtypes=[ct.c_char_p];self.lib.wg_batch.argtypes=[d,ct.c_int,b,i,ct.c_int,d,i,i]
        if self.lib.wg_init(str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf').encode()):raise RuntimeError(self.lib.wg_error().decode())
        mask=json.loads((STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json').read_text())
        self.mask=np.asarray([np.ravel_multi_index(v['index'],(38,38,23)) for v in mask['voxels']],np.int32)
        self.queries=0
    def query(self,q,grid):
        q=np.ascontiguousarray(np.atleast_2d(q),float);grid=np.ascontiguousarray(grid,np.uint8)
        d=np.empty(len(q));ids=np.empty(len(q),np.int32);links=np.empty(len(q),np.int32)
        if self.lib.wg_batch(q,len(q),grid,self.mask,len(self.mask),d,ids,links):raise RuntimeError(self.lib.wg_error().decode())
        self.queries+=len(q)
        return list(zip(d,ids,links))


def refine(poses,grid,geometry,lever,current,origin,cache):
    # Discrete geometry is the frozen primitive volume, no enclosing spheres.
    keep=np.r_[True,np.any(np.diff(poses,axis=0)!=0,axis=1)]
    poses=np.ascontiguousarray(poses[keep]);length=np.r_[0.,np.cumsum((abs(np.diff(poses,axis=0))@lever.T).max(axis=1))]
    evaluated={}
    def at(index):
        nonlocal current
        if index not in evaluated:
            key=poses[index].tobytes()
            if key not in cache:cache[key]=geometry.query(poses[index:index+1],grid)[0]
            value,cell,link=cache[key];evaluated[index]=float(value)
            if value<current['distance_m']:
                current=dict(origin,distance_m=float(value),cell=int(cell),link=LINKS[int(link)],predicted_q=poses[index].tolist())
        return evaluated[index]
    if not len(poses):raise RuntimeError('Empty shared TB1 stop')
    stack=[(0,len(poses)-1)];at(0);at(len(poses)-1)
    while stack:
        left,right=stack.pop()
        if right-left<=1:continue
        lower=min(at(left),at(right))-.5*(length[right]-length[left])
        if lower>=current['distance_m']-1e-6:continue
        middle=(left+right)//2;at(middle);stack.extend(((left,middle),(middle,right)))
    return current


def run(tag,geometry,motion,parameters):
    destination=OUT/'CF'/tag;existing=destination/'numerical_minimum.json'
    if existing.exists() and json.loads(existing.read_text())['parameter_sha256']==sha(OUT/'TB1/parameters.json'):
        print('CF minimum retained',tag,flush=True);return
    with np.load(destination/'bag_inputs.npz') as z:
        command=z['commands'].copy();joint=z['joint'].copy();grids=z['grids'].copy();stamps=z['grid_stamp_ns'].copy()
    command=command[np.argsort(command[:,0],kind='stable')];joint=joint[np.argsort(joint[:,0],kind='stable')]
    order=np.argsort(stamps,kind='stable');grids=grids[order];stamps=stamps[order]
    folder,start,end,target,_=context(tag);new=NewInputs(tag,folder,grids,stamps) if tag in NEW else None
    delta=json.loads((OUT/'CF/delay_bound.json').read_text())['delta_ns'];modes=['consumed'] if new else ['latest_published','published_before_t_minus_Delta']
    best={m:dict(distance_m=float('inf')) for m in modes};lever=np.asarray([parameters['lever_m'][l] for l in LINKS]);begin=geometry.queries
    times=np.arange(start,end,10_000_000,dtype=np.int64)
    for number,t in enumerate(times):
        state=joint[np.searchsorted(joint[:,0],int(t)-1_000_000,side='right')-1];stamp=int(state[0]);q=state[1:8];dq=state[8:15]
        if new:
            histories,maps,_=new.sources(int(t),stamp);maps_by_mode={'consumed':maps}
        else:
            issued=command[command[:,0]<=t];histories=[ordered_history(issued[:,0],issued[:,1:8],stamp)]
            maps_by_mode={m:[('published:'+str(int(stamps[i])),grids[i])] for m,i in zip(modes,[np.searchsorted(stamps,int(t)-lag,side='right')-1 for lag in (0,delta)])}
        predictions=[motion.predict(q,dq,stamp,int(t),*history,latency_ns=parameters['latency_ns'])['q'] for history in histories]
        # Cache only within this decision; same-state old map scenarios can
        # share geometry queries, while differing maps never share a result.
        caches={}
        for mode,maps in maps_by_mode.items():
            for key,grid in maps:
                identity=hashlib.sha256(grid.tobytes()).digest();cache=caches.setdefault(identity,{})
                for history_no,poses in enumerate(predictions):
                    best[mode]=refine(poses,grid,geometry,lever,best[mode],dict(t_ns=int(t),measured_q=q.tolist(),map_key=key,history_alternative=history_no),cache)
        if (number+1)%400==0:print('CF numerical min',tag,number+1,'/',len(times),'queries',geometry.queries-begin,flush=True)
    from a1_oracle import Oracle
    oracle=Oracle()
    for row in best.values():
        ee=oracle.transforms(np.asarray(row['measured_q']))['EE_link'][0,:3,3]
        row['target_distance_m']=float(np.linalg.norm(ee-target));row['distance_mm']=1000*row['distance_m']
    save(existing,dict(parameter_sha256=sha(OUT/'TB1/parameters.json'),TB1_qualified=False,modes=best,origins=len(times),geometry_pose_queries=geometry.queries-begin,
        numerical_tolerance_m=1e-6,prediction_sample_period_s=.001,
        definition='Minimum over every10ms counterfactual origin and its common TB1 prediction1ms nodes, all feasible recorded input alternatives, exact frozen collision primitives and22cell mask. Lipschitz pruning bounds the reported numerical minimum error by1micrometre. The separate common continuous proof certifies the5mm threshold; this number is not an exact continuous minimum or measured stopping distance.'))
    print('CF minimum complete',tag,[(k,v['distance_mm']) for k,v in best.items()],flush=True)


if __name__=='__main__':
    from exclusive_compute import allocation
    with allocation('offline TB1 numerical minimum refinement',parallel_offline=True):
        geometry=Geometry();motion=Motion();parameters=json.loads((OUT/'TB1/parameters.json').read_text())
        for tag in sys.argv[1:] or WINDOWS+XG+NEW:run(tag,geometry,motion,parameters)
