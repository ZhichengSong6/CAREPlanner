"""Independent stimulus oracle; never consults monitor acceptance.

Exact frozen sphere/box/cylinder distances, whole primitive volumes and a
separate joint-Lipschitz enclosure between poses. This file is bench/offline
only and is never installed in an observation-search or command process.
"""
import json,sys
import numpy as np
from round24_common import *
sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),
                 str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
from compute_fixed_mount_mask import RobotGeometry,distance,radius

class Geometry:
    def __init__(self):
        self.urdf=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        self.model=RobotGeometry(self.urdf)
        self.table=json.loads((OUT/'TB2/e_M.json').read_text())
        self.lever=np.array([self.table['lever_m'][l]for l in LINKS])
        self.ids=np.arange(38*38*23)
        self.points=np.array(np.unravel_index(self.ids,(38,38,23))).T*.05+[-.95,-.95,0.]
        mask=json.loads((STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json').read_text())['voxels']
        self.mask={np.ravel_multi_index(v['index'],(38,38,23))for v in mask}
        self.parts=[p for p in self.model.primitives if p['link']in LINKS]
    def candidates(self,q,margin=.1):
        frames=self.model.poses(LINKS,np.atleast_2d(q));selected=np.zeros(len(self.ids),bool)
        for p in self.parts:
            T=frames[p['link']]@p['origin'];centers=T[:,:3,3];r=radius(p)+margin
            for c in centers:
                selected|=np.all(abs(self.points-c)<=r+1e-12,axis=1)
        if self.mask:selected[list(self.mask)]=False
        return self.ids[selected]
    def gaps(self,q,points):
        q=np.atleast_2d(q);points=np.atleast_2d(points);frames=self.model.poses(LINKS,q)
        result=np.full((len(q),len(points),7),np.inf)
        for p in self.parts:
            T=frames[p['link']]@p['origin']
            local=np.einsum('npi,nij->npj',points[None]-T[:,None,:3,3],T[:,:3,:3])
            j=LINKS.index(p['link']);result[:,:,j]=np.minimum(result[:,:,j],distance(p,local))
        return result
    def sweep(self,q,points,required):
        """All continuous linear joint intervals, independently of TB2 checks."""
        q=np.atleast_2d(q);required=np.asarray(required,float)
        if required.shape!=(7,)or np.any(required<=0):raise ValueError('Seven positive link margins required')
        gap=self.gaps(q,points);sample=gap.min(axis=0)
        if len(q)>1:
            padding=abs(np.diff(q,axis=0))@self.lever.T/2
            continuous=np.minimum(gap[:-1],gap[1:])-padding[:,None,:]
            lower=np.minimum(sample,continuous.min(axis=0))
        else:lower=sample
        return dict(lower_ratio=(lower/required).min(axis=1),upper_ratio=(sample/required).min(axis=1),
                    minimum_sampled_m=sample.min(axis=1),lower_clearance_m=lower.min(axis=1))
    def refined_sweep(self,q,points,required,subdivision=8):
        # The canonical forecast is ZOH and joint-linear between its1ms nodes.
        # Refine this independent geometric enclosure to125us, without changing
        # the predictor, coefficients or actual physical sampling contract.
        if len(q)>1:
            fraction=np.arange(subdivision,dtype=float)/subdivision
            q=np.concatenate(((q[:-1,None,:]+fraction[None,:,None]*np.diff(q,axis=0)[:,None,:]).reshape(-1,7),q[-1:]))
        return self.sweep(q,points,required)
    def boundary(self,q,required):
        ids=self.candidates(q[::max(1,len(q)//12)],float(np.max(required))*1.05)
        if not len(ids):return []
        measured=self.sweep(q,self.points[ids],required)
        possible=np.flatnonzero((measured['lower_ratio']<=1.05)&(measured['upper_ratio']>=1.))
        rows=[]
        for start in range(0,len(possible),16):
            chosen=possible[start:start+16];fine=self.refined_sweep(q,self.points[ids[chosen]],required)
            for j,i in enumerate(chosen):
                if fine['lower_ratio'][j]>=1. and fine['upper_ratio'][j]<=1.05:
                    rows.append(dict(cell=int(ids[i]),point=self.points[ids[i]].tolist(),lower_ratio=float(fine['lower_ratio'][j]),upper_ratio=float(fine['upper_ratio'][j]),independent_subdivision=8))
        return rows
