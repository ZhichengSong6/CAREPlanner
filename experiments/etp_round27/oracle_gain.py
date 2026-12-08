"""EtP-only O3 UNKNOWN-union gain; no planner, command or learned model.

The user explicitly authorizes the evaluation O3 oracle for this external
baseline. Four frozen ablation actors never import this module. FK is computed
once per candidate; ray geometry/clip rules remain those of the O3 evaluator.
"""
import time
import xml.etree.ElementTree as ET
import numpy as np


class OracleGain:
    def __init__(self, oracle, world, chunk=256):
        self.oracle=oracle
        if chunk!=256:raise ValueError('Fixed implementation batch size256')
        self.chunk=chunk;self.boxes=[]
        for model in ET.parse(world).findall('.//world/model'):
            box=model.find('link/collision/geometry/box/size')
            if box is None:raise ValueError('Unsupported O3 scene geometry')
            pose=np.fromstring(model.findtext('pose','0 0 0 0 0 0'),sep=' ')
            if len(pose)!=6 or np.any(abs(pose[3:])>1e-12):raise ValueError('Rotated box unsupported by reference O3')
            size=np.fromstring(box.text,sep=' ')
            if len(size)!=3 or np.any(size<=0):raise ValueError('Invalid box')
            self.boxes.append((pose[:3]-size/2,pose[:3]+size/2))

    def _reference_labels(self,q,points):
        p=np.asarray(points,float).reshape(-1,3);q=np.asarray(q,float).reshape(1,7)
        if not np.isfinite(p).all()or not np.isfinite(q).all():raise ValueError('Finite coordinates required')
        heads,body=self.oracle.frames(q)
        result=[]
        for left in range(0,len(p),self.chunk):
            pts=np.ascontiguousarray(p[left:left+self.chunk]);n=len(pts)
            h=np.ascontiguousarray(np.repeat(heads,n,axis=0));b=np.ascontiguousarray(np.repeat(body,n,axis=0))
            local=np.einsum('nsji,nsj->nsi',h[:,:,:3,:3],pts[:,None]-h[:,:,:3,3])
            x,y,z=np.moveaxis(local,-1,0)
            frustum=((abs(x)<=z*np.tan(self.oracle.hfov/2))&(abs(y)<=z*np.tan(self.oracle.vfov/2))&(z>=.02)&(z<=.75))
            blocked=np.zeros(frustum.shape,np.uint8)
            self.oracle.lib.a1_occluded(self.oracle.handles,b,h,pts,np.ascontiguousarray(frustum,np.uint8),n,len(self.oracle.parts),blocked)
            o2=frustum&~blocked.astype(bool)
            start_z=h[:,:,2,3];delta_z=pts[:,None,2]-start_z
            ratio=np.divide(-start_z,delta_z,out=np.full_like(delta_z,np.inf),where=abs(delta_z)>1e-15)
            near=np.divide(.02,z,out=np.full_like(z,np.inf),where=z>0)
            scene=(ratio>near)&(ratio<1.-1e-9)
            origin=h[:,:,:3,3];direction=pts[:,None]-origin;parallel=abs(direction)<1e-15
            for low,high in self.boxes:
                outside=np.any(parallel&((origin<low)|(origin>high)),axis=2)
                first=np.divide(low-origin,direction,out=np.zeros_like(direction),where=~parallel)
                second=np.divide(high-origin,direction,out=np.zeros_like(direction),where=~parallel)
                entry=np.where(parallel,-np.inf,np.minimum(first,second)).max(axis=2)
                exit=np.where(parallel,np.inf,np.maximum(first,second)).min(axis=2)
                scene|=~outside&(entry<=exit)&(exit>=near)&(entry<1.-1e-9)
            result.append(o2&~scene)
        return np.concatenate(result)if result else np.zeros((0,8),bool)

    def labels(self,q,points):
        """Same O3 predicates, skipping points outside all eight frusta."""
        p=np.asarray(points,float).reshape(-1,3);q=np.asarray(q,float).reshape(1,7)
        if not np.isfinite(p).all()or not np.isfinite(q).all():raise ValueError('Finite coordinates required')
        heads,body=self.oracle.frames(q)
        local=np.einsum('sji,nsj->nsi',heads[0,:,:3,:3],p[:,None]-heads[0,:,:3,3])
        x,y,z=np.moveaxis(local,-1,0)
        frustum=((abs(x)<=z*np.tan(self.oracle.hfov/2))&(abs(y)<=z*np.tan(self.oracle.vfov/2))&(z>=.02)&(z<=.75))
        active=np.flatnonzero(frustum.any(axis=1));result=np.zeros((len(p),8),bool)
        for left in range(0,len(active),self.chunk):
            cancel=getattr(self,'check_cancel',None)
            if cancel is not None:cancel()
            ids=active[left:left+self.chunk];pts=np.ascontiguousarray(p[ids]);n=len(ids)
            h=np.ascontiguousarray(np.repeat(heads,n,axis=0));b=np.ascontiguousarray(np.repeat(body,n,axis=0))
            blocked=np.zeros((n,8),np.uint8)
            self.oracle.lib.a1_occluded(self.oracle.handles,b,h,pts,np.ascontiguousarray(frustum[ids],np.uint8),n,len(self.oracle.parts),blocked)
            o2=frustum[ids]&~blocked.astype(bool)
            start_z=h[:,:,2,3];delta_z=pts[:,None,2]-start_z
            ratio=np.divide(-start_z,delta_z,out=np.full_like(delta_z,np.inf),where=abs(delta_z)>1e-15)
            near=np.divide(.02,z[ids],out=np.full_like(z[ids],np.inf),where=z[ids]>0)
            scene=(ratio>near)&(ratio<1.-1e-9)
            origin=h[:,:,:3,3];direction=pts[:,None]-origin;parallel=abs(direction)<1e-15
            for low,high in self.boxes:
                outside=np.any(parallel&((origin<low)|(origin>high)),axis=2)
                first=np.divide(low-origin,direction,out=np.zeros_like(direction),where=~parallel)
                second=np.divide(high-origin,direction,out=np.zeros_like(direction),where=~parallel)
                entry=np.where(parallel,-np.inf,np.minimum(first,second)).max(axis=2)
                exit=np.where(parallel,np.inf,np.maximum(first,second)).min(axis=2)
                scene|=~outside&(entry<=exit)&(exit>=near)&(entry<1.-1e-9)
            result[ids]=o2&~scene
        return result

    def evaluate(self,q,unknown_centers,map_identity):
        started=time.perf_counter_ns();p=np.asarray(unknown_centers,float).reshape(-1,3)
        if not map_identity:raise ValueError('An actual consumed map identity is required')
        if not np.isfinite(p).all()or np.any((p<[-.95,-.95,0])|(p>[.95,.95,1.15])):
            raise ValueError('Gain points must be inside the registered workspace')
        # Snapshot construction supplies UNKNOWN only. Detect duplicates here
        # so a malformed input can never earn duplicate sensor/cell credit.
        if len(np.unique(p,axis=0))!=len(p):raise ValueError('Duplicate UNKNOWN centers')
        labels=self.labels(q,p);visible=labels.any(axis=1)
        witness=None
        if visible.any():
            index=int(np.flatnonzero(visible)[0]);sensor=int(np.flatnonzero(labels[index])[0])
            witness=dict(point=p[index].tolist(),sensor=sensor)
        return dict(G=int(visible.sum()),visible_unknown_ids=np.flatnonzero(visible).tolist(),
            witness=witness,map_identity=map_identity,wall_s=(time.perf_counter_ns()-started)/1e9,
            oracle='O3_actual_sensor_visual_mesh_ground_scene_boxes',VisCDF_queries=0)
