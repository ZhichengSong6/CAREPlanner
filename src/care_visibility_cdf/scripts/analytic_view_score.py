"""AV-A: native FOV/LOS score, original projection/root/ascent algorithm.

Plane margins are normalized by their joint Jacobian. At binary LOS boundaries
there is no classical derivative; the occlusion cap uses zero subgradient.
No additional candidate generator, LP solver, or changed iteration budget.
"""
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from geometry_visibility_backend import AnalyticGeometry,audit

class AnalyticViewScore(nn.Module):
    def __init__(self,urdf):
        super().__init__();self.nominal=AnalyticGeometry(urdf);self.conservative=AnalyticGeometry(urdf)
        self.runtime=None;self.calls=0;self._audit_value_source='analytic_fov_los'
        self.register_buffer('_device_anchor',torch.zeros(0),persistent=False)
    @staticmethod
    def planes(model,hfov,vfov,low,high,erosion):
        x,y=math.tan(math.radians(hfov)/2),math.tan(math.radians(vfov)/2)
        nx,ny=math.hypot(1,x),math.hypot(1,y)
        model.normals=np.array([[1/nx,0,x/nx],[-1/nx,0,x/nx],[0,1/ny,y/ny],[0,-1/ny,y/ny],[0,0,1],[0,0,-1]])
        model.offsets=np.array([0,0,0,0,-low,high])-erosion
        model.cached.clear()
    def configure(self,runtime):
        self.runtime=runtime
        self.nominal=AnalyticGeometry(runtime.reference_urdf_path)
        self.conservative=AnalyticGeometry(runtime.reference_urdf_path)
        self.planes(self.nominal,runtime.nom_hfov,runtime.nom_vfov,runtime.nom_z_min,runtime.nom_z_max,0.)
        self.planes(self.conservative,runtime.cons_hfov,runtime.cons_vfov,runtime.cons_z_min,runtime.cons_z_max,runtime.cons_delta+runtime.min_conservative_g)
        audit('AVA_native_filter_parameters',source='analytic_fov_los',neural_loads=0,neural_forwards=0,
            nominal=[runtime.nom_hfov,runtime.nom_vfov,runtime.nom_z_min,runtime.nom_z_max],
            conservative=[runtime.cons_hfov,runtime.cons_vfov,runtime.cons_z_min,runtime.cons_z_max,runtime.cons_delta,runtime.min_conservative_g],
            allow_nominal=runtime.allow_nominal_proposals,primitive_los=runtime.require_primitive_los,
            optimizer='unchanged F0 projection/root/ascent',binary_los_subgradient=0.)
    def _value_sensor(self,inputs,sid):
        if self.runtime is None:raise RuntimeError('AV-A native filter parameters not yet bound')
        score=self.nominal.forward_sensor(inputs,sid)
        if not self.runtime.allow_nominal_proposals:score=torch.minimum(score,self.conservative.forward_sensor(inputs,sid))
        x=inputs.detach().cpu().numpy();blocked=[]
        # Use exactly the existing primitive ray model, with the same robot,
        # ray args and optional known-occupied external filter as F0.
        for row in x:
            geometry=self.runtime._approach_order_geometry(row[:3][None],row[3:],sid)
            stop=geometry['per_point'][0]['primitive_self_occluded']
            external=getattr(self.runtime,'external_occlusion_check',None)
            if external is not None:stop=bool(stop or external(row[:3][None],row[3:],sid).get('blocked',False))
            blocked.append(bool(stop))
        mask=torch.as_tensor(blocked,device=inputs.device,dtype=torch.bool)
        return torch.where(mask,torch.minimum(score,torch.full_like(score,-1e-6)),score)
    def _sensors(self,inputs):
        self.calls+=1;audit('AVA_score',source='analytic_fov_los',call=self.calls,rows=len(inputs),neural_forwards=0)
        return torch.stack([self._value_sensor(inputs,s) for s in range(8)],dim=1)
    def _record(self,inputs,result,heads,began):
        stream=getattr(self,'_query_audit',None)
        if stream is not None:stream.record(inputs,result,heads,began)
        return result
    def forward_sensor(self,inputs,sid):
        began=time.perf_counter_ns()
        return self._record(inputs,self._value_sensor(inputs,sid),[sid+1],began)
    def forward_sensors(self,inputs):
        began=time.perf_counter_ns()
        return self._record(inputs,self._sensors(inputs),list(range(1,9)),began)
    def forward_union(self,inputs):
        began=time.perf_counter_ns()
        return self._record(inputs,self._sensors(inputs).max(dim=1).values,[0],began)
    def forward(self,inputs):
        began=time.perf_counter_ns();sensors=self._sensors(inputs)
        result=torch.cat([sensors.max(dim=1).values[:,None],sensors],dim=1)
        return self._record(inputs,result,list(range(9)),began)

def load(device):
    from r1_visibility_model import HierarchicalSensorView
    from viscdf_query_audit import attach
    urdf=Path(__file__).resolve().parents[2]/'arm_description/urdf/Arm.urdf'
    full=AnalyticViewScore(urdf).to(device).eval();attach(full)
    audit('AVA_loaded',source='analytic_fov_los',neural_loads=0,neural_forwards=0)
    metadata=dict(format='AVA_native_filter_score',args={},runtime_adapter=dict(model_type='analytic_fov_los',
        checkpoint_sha256='none',neural_weights_loaded=False,value_kind='local_linearized_joint_margin_rad'))
    return HierarchicalSensorView(full),metadata
