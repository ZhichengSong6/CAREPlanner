"""Default-off, independent selection/guidance ablations; no safety authority."""
import os
from contextlib import contextmanager

def record_fallback(kind,**evidence):
    if os.environ.get('CARE_VISCDF_AUDIT_LOG')!='true':return
    import json,time
    from pathlib import Path
    from viscdf_query_audit import QueryAudit
    row=dict(kind=kind,ros_ns=QueryAudit.stamp(),monotonic_ns=time.monotonic_ns(),**evidence)
    with(Path(os.environ['CARE_VISCDF_AUDIT_DIR'])/('guidance_scope_%d.jsonl'%os.getpid())).open('a')as f:
        f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')

def geometric_guidance():
    return os.environ.get('CARE_AV_GEOMETRIC_GUIDANCE','false')=='true'

@contextmanager
def scope(model,role):
    full=getattr(model,'full_model',model)
    audit=getattr(full,'_query_audit',None)
    if audit is None:
        yield None
        return
    old=getattr(audit.local,'role',None)
    audit.local.role=role
    try:yield audit
    finally:
        if old is None:
            del audit.local.role
        else:audit.local.role=old

def native_values(runtime,points,q,sensor=None):
    """Random-pose proposal compatibility retains C2's original predicates.

    Only proposal values use this helper. The globally shared V1 stays intact
    for actual movement guidance, native safety consumers and D4 measurement.
    """
    import torch
    from random_view_model import RandomNativePredicates
    full=getattr(runtime,'_random_compatibility_model',None)
    if full is None:
        full=RandomNativePredicates().to(runtime.device).eval()
        full.configure(runtime);runtime._random_compatibility_model=full
    p=torch.as_tensor(points,dtype=torch.float32,device=runtime.device).reshape(-1,3)
    qq=torch.as_tensor(q,dtype=torch.float32,device=runtime.device).reshape(1,7).expand(len(p),7)
    inputs=torch.cat((p,qq),dim=-1)
    with torch.no_grad():
        value=full.forward_union(inputs)if sensor is None else full.forward_sensor(inputs,int(sensor))
    return value.detach().cpu().numpy().astype(float)
