"""Independent native geometry checks before generated-scene feasibility."""
import ctypes as ct,json
import numpy as np
from round24_common import *
from generate_scenes import Geometry

def run(g):
    a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    old=ct.CDLL(str(TMP/'scene_geometry_5662f1906c67f376.so'))
    old.scene_clearance.argtypes=[ct.POINTER(ct.c_void_p),a,ct.c_int,i,a,ct.c_int,a]
    cases=[];boxes=np.array([[.35,.1,.6,.12,.16,.2],[-.4,-.3,.7,.14,.2,.18]])
    for q in(np.zeros(7),np.array([.2,-.15,.3,-.1,.2,-.2,.1]),np.array([-.3,.15,-.2,.2,-.1,.15,-.1])):
        observed=np.empty(3);old.scene_clearance(g.handles,g.body(q),len(g.parts),g.owners,boxes,len(boxes),observed)
        lower=g.clearance(q,boxes)
        if not np.isfinite(lower).all()or np.any(lower>observed+1e-9):raise RuntimeError('New mesh lower bound exceeded independent original FCL minimum')
        cases.append(dict(q=q.tolist(),original_exact_or_ground_AABB_m=observed.tolist(),new_lower_bounds_m=lower.tolist()))
    q=np.array([.15,-.1,.2,-.15,.1,-.1,.05]);differences=[]
    for j in range(7):
        velocity=np.zeros(7);velocity[j]=1e-4;bounds=[]
        for pose in(q-velocity,q+velocity):
            values=np.empty(len(g.internal_levers));empty=np.empty((0,6))
            n=g.lib.scene_constraints(g.handles,g.body(pose),len(g.parts),g.owners,empty,0,14,values)
            if n!=len(values):raise RuntimeError('Exact oracle constraint identity changed')
            bounds.append(values)
        actual=abs(bounds[1]-bounds[0]);limit=g.internal_levers[:,j]*2e-4
        if np.any(actual>limit+1e-8):raise RuntimeError('Material-motion lever bound failed including common-ancestor cancellation')
        differences.append(dict(joint=JOINTS[j],max_excess_m=float(max(0.,(actual-limit).max())),constraints=len(limit)))
    save(OUT/'GEN/geometry_validation.json',dict(passed=True,new_geometry_sha256=sha(g.binary),original_geometry_sha256=sha(TMP/'scene_geometry_5662f1906c67f376.so'),lower_bound_checks=cases,lever_checks=differences,
        scope='Conservative AABB shortcut checked against independently retained original FCL implementation. Every relative/ground lever checked with exact FCL at symmetric perturbations. Formal whole-interval guarantee follows the geometric lever derivation; these fixtures check implementation identities.'))
    print('GEN actual-mesh lower bounds and all7relative lever checks PASS',flush=True)

if __name__=='__main__':
    with allocation('validate offline scene geometry and continuous relative-motion proof'):run(Geometry())
