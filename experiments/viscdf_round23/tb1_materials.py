"""Whole collision-material bounds, not nearest-point or sparse-point claims."""
import numpy as np

LINKS=['link1','link2','link3','link4','wrist_link1','wrist_link2','wrist_link3']
SPEED_UPPER=np.array([0.,.005,.02,.05,.1,.2,.5,1.,1.5,1.8,2.05,2.255,2.5,3.,4.,6.,8.,12.,16.])

def levers(oracle,parts):
    from round23_common import JOINTS
    result=np.zeros((7,7))
    for part in parts:
        chain=oracle.chain(part['link']);radius=float(np.linalg.norm(part['points'],axis=1).max()+part['cover'])
        for index,joint in enumerate(chain):
            name=joint.get('name')
            if name not in JOINTS:continue
            distance=radius
            for downstream in chain[index+1:]:
                origin=downstream.find('origin')
                if origin is not None:distance+=float(np.linalg.norm(np.fromstring(origin.get('xyz','0 0 0'),sep=' ')))
            j=JOINTS.index(name);link=LINKS.index(part['link']);result[link,j]=max(result[link,j],distance)
    return result

def bin_speed(lever,dq):
    return abs(np.asarray(dq))@np.asarray(lever).T

def bins(speed):
    # Canonical numerical zero contributes at most1nm over the stop horizon.
    value=np.where(np.asarray(speed)<=1e-9,0.,speed)
    result=np.searchsorted(SPEED_UPPER,value,side='left')
    if np.any(result>=len(SPEED_UPPER)):raise RuntimeError('Material speed outside enrolled domain')
    return result

def differences(oracle,parts,predicted,actual):
    predicted=np.asarray(predicted);actual=np.asarray(actual)
    if predicted.shape!=actual.shape:raise ValueError('Corresponding material poses required')
    count=len(predicted);frames=oracle.transforms(np.concatenate((predicted,actual)))
    result=np.zeros((count,7))
    for part in parts:
        T=frames[part['link']];rotation=T[count:,:3,:3]-T[:count,:3,:3];translation=T[count:,:3,3]-T[:count,:3,3]
        delta=np.einsum('nij,pj->npi',rotation,part['points'])+translation[:,None,:]
        bound=np.linalg.norm(delta,axis=2).max(axis=1)
        if part['cover']:bound+=np.linalg.svd(rotation,compute_uv=False)[:,0]*part['cover']
        index=LINKS.index(part['link']);result[:,index]=np.maximum(result[:,index],bound)
    return np.nextafter(result,np.inf)

def speeds(oracle,parts,q,dq,upper=True):
    q=np.asarray(q);dq=np.asarray(dq);eps=1e-6;count=len(q)
    frames=oracle.transforms(np.concatenate((q-eps*dq,q+eps*dq)))
    result=np.zeros((count,7))
    for part in parts:
        T=frames[part['link']];rotation=(T[count:,:3,:3]-T[:count,:3,:3])/(2*eps);translation=(T[count:,:3,3]-T[:count,:3,3])/(2*eps)
        velocity=np.einsum('nij,pj->npi',rotation,part['points'])+translation[:,None,:]
        bound=np.linalg.norm(velocity,axis=2).max(axis=1)
        if upper and part['cover']:bound+=np.linalg.svd(rotation,compute_uv=False)[:,0]*part['cover']
        index=LINKS.index(part['link']);result[:,index]=np.maximum(result[:,index],bound)
    return result

def interpolate(times,values,query):
    return np.column_stack([np.interp(query,times,values[:,j]) for j in range(values.shape[1])])

def description():
    return dict(materials='Same frozen collision primitives used by measured UNKNOWN distance. Box vertices exactly maximize affine displacement norm. Cylinder cap circles use128angles plus rotation-operator-norm times angular cover radius; sphere six-axis directions use the corresponding sphere cover radius. Convexity covers each primitive volume.',
        error='Corresponding physical material, not shortest distance to a predicted body; every retained1ms pre/post pose is checked.',
        speed='e bins use the reproducible geometric whole-link speed upper bound sum(lever[j]*abs(command[j])). Levers are independently reconstructed from frozen joint origins and collision material extents. Actual directional material speeds are reported separately for physical strata. Brake e bin is fixed at stop origin, never rebinned to zero at the end of a fast stop.',
        zero_threshold_mps=1e-9,numerical_outward_position_m=1e-9,
        source_bins='Normal: planning-reference trajectory and its hypothetical stop from the same origin; this includes initial tracking error and brake error together. Brake: measured-state plus causally issued-command stop. Each link uses max of the two observed source bounds. Unobserved bins stay unsupported; no full-speed maximum fills a low bin.')
