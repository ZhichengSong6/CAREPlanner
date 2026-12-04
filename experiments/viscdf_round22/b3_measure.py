"""Read-only I1/material features; actuator identity qualification is separate.

F0_context below identifies the geometry/source checkout only. The actual
round22 expiring actuator differs from the stock XG/F0 controller; see the
binding audit, which blocks B3 qualification without fresh actual-F0 evidence.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from common import ROOT, WORKTREE, F0_SOURCE, STUDY, OUT, sha, save
ARCHIVE=ROOT/'.worktrees/online-planner-612'
sys.path.insert(0,str(ARCHIVE/'experiments/online_handoff_612'))
sys.path.insert(0,str(ARCHIVE/'scripts'))
import round19_features as features
import audit_g2_material as material
import round9_physical_sources as sources
from round9_physical_sources import Trial
from b3_design import NODES


def configure(historical=False):
    # Change analysis-module context only, never archived source or data.
    for module in list(sys.modules.values()):
        file=getattr(module,'__file__',None)
        if file and str(file).startswith(str(ARCHIVE)) and hasattr(module,'W'):
            module.W=ARCHIVE if historical else F0_SOURCE
    features.NODES=np.array(NODES)
    material.EDGES=np.array(NODES)
    features.stage=lambda root:OUT/'B3'


def one(cohort,path,historical=False):
    configure(historical)
    label=('retrospective_'+cohort.parent.name+'_'+cohort.name) if historical else 'B3_'+cohort.name
    original_read=sources.read;normalization=None
    original_record=json.loads(path.read_text())
    owner=original_record['execution_stamp_ns'];sent=original_record['trigger_ros_ns']
    receipts=[int(t) for t,message in original_record.get('native_log',[])
              if message.endswith('execution VBC stop token='+str(owner))]
    # Different ROS processes may cache adjacent /clock messages. If the
    # unique matching callback is1ms before the sender's cached stamp, retain
    # BOTH raw values and start the source-age/stop enclosure at the earlier
    # one. This enlarges the examined history; no timestamp is moved later.
    if historical and len(receipts)==1 and 0<sent-receipts[0]<=1_000_000:
        earlier=receipts[0]
        normalization=dict(reason='Adjacent cached ROS clock stamps; conservative earlier bound',
                           original_sender_ns=sent,original_receiver_ns=earlier,effective_trigger_ns=earlier,
                           raw_trial_sha256=sha(path),raw_data_modified=False)
        def conservative_read(file):
            value=original_read(file)
            if Path(file)==path:value=dict(value,trigger_ros_ns=earlier)
            return value
        sources.read=conservative_read
    try:result=features.measure((ROOT,label,cohort,path))
    finally:sources.read=original_read
    if result.get('valid'):
        try:
            if normalization is not None:sources.read=conservative_read
            x=Trial(cohort,path)
        finally:sources.read=original_read
        result['timing']=x.times
        result['maximum_actual_abs_joint_velocity_rad_s']=np.maximum(abs(x.phy['v']).max(axis=0),abs(x.phy['post_v']).max(axis=0)).tolist()
        result['method_source_sha256']={name:sha(ARCHIVE/'experiments/online_handoff_612'/name)
            for name in ['round19_features.py','audit_g2_material.py','round9_physical_sources.py']}
        result['F0_context']=not historical
        if normalization is not None:result['clock_enclosure']=normalization
    save(OUT/'B3/features'/label/path.name,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cohort',default='fit');p.add_argument('--limit',type=int)
    p.add_argument('--historical',type=Path);a=p.parse_args()
    cohort=a.historical if a.historical else OUT/'B3'/a.cohort
    paths=sorted((cohort/'trials').glob('*.json'))
    if a.limit:paths=paths[:a.limit]
    result=[]
    for i,path in enumerate(paths):
        row=one(cohort,path,bool(a.historical));result.append(row)
        if i%25==0:print('B3 features',i+1,'/',len(paths),'valid',row.get('valid'),row.get('error'),flush=True)
    save(OUT/'B3'/('features_'+cohort.name+'.json'),dict(trials=len(result),valid=sum(r.get('valid',False) for r in result),
        invalid=[dict(index=r['index'],error=r.get('error')) for r in result if not r.get('valid')]))
