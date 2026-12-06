"""AV-R compatibility telemetry: native Boolean predicates, no learned model.

The random chooser never consumes these channels. Legacy observation records
still need nine channels; +1/-1 explicitly encodes native visibility, not CDF
distance. No Jacobian, optimization or neural inference is performed.
"""
import time
import numpy as np
import torch
from torch import nn

class RandomNativePredicates(nn.Module):
    def __init__(self):
        super().__init__();self.runtime=None
        self._audit_value_source='random_native_filter_diagnostics'
        self.register_buffer('_device_anchor',torch.zeros(0),persistent=False)
    def configure(self,runtime):self.runtime=runtime
    def _sensor(self,inputs,sid):
        if self.runtime is None:raise RuntimeError('AV-R native parameters not configured')
        if inputs.requires_grad:raise RuntimeError('AV-R must not invoke a value/gradient optimizer')
        result=[]
        for row in inputs.detach().cpu().numpy():
            p=np.asarray(row[:3],float)[None];q=np.asarray(row[3:],float)
            if not self.runtime.allow_nominal_proposals:
                from random_view_search import point_passes
                visible=point_passes(self.runtime,self.runtime._candidate_geometry(p,q,sid))[0]
            else:
                native=self.runtime._approach_order_geometry(p,q,sid)['per_point'][0]
                visible=native['nominal_margin']>=0 and not native['primitive_self_occluded']
                external=getattr(self.runtime,'external_occlusion_check',None)
                if visible and external is not None:visible=not external(p,q,sid).get('blocked',False)
            result.append(1. if visible else -1.)
        return torch.tensor(result,dtype=inputs.dtype,device=inputs.device)
    def _record(self,inputs,result,heads,began):
        stream=getattr(self,'_query_audit',None)
        if stream is not None:stream.record(inputs,result,heads,began)
        return result
    def forward_sensor(self,inputs,sid):
        began=time.perf_counter_ns()
        return self._record(inputs,self._sensor(inputs,sid),[sid+1],began)
    def forward_sensors(self,inputs):
        began=time.perf_counter_ns();sensors=torch.stack([self._sensor(inputs,s)for s in range(8)],dim=1)
        return self._record(inputs,sensors,list(range(1,9)),began)
    def forward_union(self,inputs):
        began=time.perf_counter_ns();sensors=torch.stack([self._sensor(inputs,s)for s in range(8)],dim=1)
        return self._record(inputs,sensors.max(dim=1).values,[0],began)
    def forward(self,inputs):
        began=time.perf_counter_ns();sensors=torch.stack([self._sensor(inputs,s)for s in range(8)],dim=1)
        return self._record(inputs,torch.cat([sensors.max(dim=1).values[:,None],sensors],dim=1),list(range(9)),began)

def load(device):
    from r1_visibility_model import HierarchicalSensorView
    from viscdf_query_audit import attach
    from geometry_visibility_backend import audit
    full=RandomNativePredicates().to(device).eval();attach(full)
    audit('AVR_loaded',source=full._audit_value_source,neural_loads=0,neural_forwards=0)
    return HierarchicalSensorView(full),dict(format='AVR_native_predicate_telemetry',args={},runtime_adapter=dict(
        model_type='random_native_filter_diagnostics',checkpoint_sha256='none',neural_weights_loaded=False,
        value_kind='signed_native_visibility_predicate; +1 visible / -1 invisible; not CDF distance'))
