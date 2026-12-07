"""Conservative producer-side proof. Unresolved forwarding never counts safe."""
import json
from pathlib import Path
import numpy as np
from runtime_common import save,sha

WIRE=np.dtype([('seq','<u8'),('begin','<u8'),('end','<u8'),('sim','<u8'),('stage','<u8'),('kind','<u8'),('owner','<u8'),('pid','<u8'),('v','<f8',7)])

def prove(folder,lo,hi,receiver_negatives):
    files=[];parts=[];errors=[]
    for p in sorted((folder/'command_audit').glob('commands_*.bin')):
        data=p.read_bytes()
        if len(data)%WIRE.itemsize:errors.append('incomplete emitter row '+p.name)
        rows=np.frombuffer(data[:len(data)//WIRE.itemsize*WIRE.itemsize],WIRE)
        if len(rows) and (np.any(np.diff(rows['seq'].astype(np.int64))!=1) or rows['seq'][0]!=1):errors.append('emitter sequence gap '+p.name)
        if np.any(rows['end']<rows['begin']):errors.append('invalid producer interval '+p.name)
        files.append(dict(file=str(p),sha256=sha(p),records=len(rows)));parts.append(rows)
    rows=np.concatenate(parts) if parts else np.empty(0,WIRE);rows=rows[np.argsort(rows['begin'],kind='stable')]
    active=rows[(rows['sim']>=lo)&(rows['sim']<=hi)]
    negative=active[(active['stage']==9)&(active['kind']==4)]
    stages=[]
    for stage in (2,3,4,5,6,7):
        selected=active[active['stage']==stage];tolerance=2_000_000 if stage in (4,7) else 100_000_000
        complete=bool(len(selected) and int(selected['sim'].min())<=lo+tolerance and int(selected['sim'].max())>=hi-tolerance)
        if stage==5:
            # Stage5 records accepted desired callbacks, not output commands.
            # Native holds legitimately reject inputs without this record.
            complete=bool(len(selected) or not np.any((active['stage']==2)&(active['kind']==1)))
        if not complete:errors.append('missing producer window coverage stage'+str(stage))
        stages.append(dict(stage=stage,records=len(selected),first_sim_ns=None if not len(selected) else int(selected['sim'].min()),
            last_sim_ns=None if not len(selected) else int(selected['sim'].max()),full_window=complete))
    receipt_below=0
    for _,text in receiver_negatives:
        fields=dict(item.split('=',1) for item in text.split() if '=' in item)
        try:below=fields.get('trajectory_source')=='predicted' and float(fields['primitive_signed_distance_m'])<.005
        except (ValueError,KeyError):below=False
        receipt_below+=int(below)
    if receipt_below>len(negative):errors.append('receiver predicted<h lacks producer decision record')
    original=0;unknown=0
    recovery_evidence=None
    controls=folder/'effective_controls.json'
    recovery_enabled=controls.exists() and json.loads(controls.read_text()).get('CARE_TB2_LOCAL_RECOVERY')=='true'
    if recovery_enabled:
        from tb2_recovery_proof import completed,inspect,EvidenceError
        try:
            model=json.loads(controls.read_text())['CARE_TB2_M_SHA256']
            recoveries=completed(folder,model)
            recovery_evidence=inspect(rows,recoveries,folder,output_window=(lo,hi))
            original=len(recovery_evidence['violations']);unknown=len(recovery_evidence['unresolved'])
            if not recovery_evidence['passed']:errors.append('Uncertified original output or unresolved provenance across local recovery')
        except (EvidenceError,OSError,ValueError,KeyError,TypeError) as exc:
            errors.append('Local recovery evidence invalid: '+str(exc));unknown=1
    elif len(negative):
        first=int(negative['begin'].min());later=active[active['end']>=first]
        original=int(np.count_nonzero((later['stage']==2)&(later['kind']==1)))
        unknown=int(np.count_nonzero(np.isin(later['stage'],[3,4,6,7])&(later['kind']==8)))
        if unknown:errors.append('downstream forwarding source unresolved after negative')
    result=dict(passed=not errors and original==0,negative_decisions=len(negative),receiver_predictions_below_h=receipt_below,
        original_outputs_after_negative=None if unknown else original,known_tracker_original_after_negative=original,
        unresolved_forwarded_after_negative=unknown,stages=stages,files=files,errors=errors,
        local_recovery_evidence=recovery_evidence,
        scope='Native executed-prediction boundary and producer publication intervals. No negative implies zero subsequent-original events when every active stage has complete producer coverage. A negative with unresolved forwarded provenance never passes.')
    save(folder/'producer_proof.json',result);return result
