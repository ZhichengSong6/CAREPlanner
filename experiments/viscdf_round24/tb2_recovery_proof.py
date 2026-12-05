"""Shared offline/live interpretation of a completed local recovery.

No global marker is changed. A recovery never erases an earlier bad output.
Malformed/incomplete/uncertified recoveries cannot authorize a new owner.
"""
import json,math
from pathlib import Path

class EvidenceError(RuntimeError):pass

def completed(folder,model_sha):
    path=folder/'stop.latch.recoveries.jsonl'
    if not path.exists():return []
    rows=[]
    for line in path.read_text().splitlines(keepends=True):
        if not line.endswith('\n'):continue
        row=json.loads(line)
        if row.get('completed')is not True:continue
        b,a=row['before_epoch'],row['after_epoch'];old,new=row['before_latch'],row['after_latch'];r=row['rest_certificate']
        if [len(b),len(a),len(old),len(new)]!=[8,8,26,26]:raise EvidenceError('Recovery dimensions invalid')
        checks=[len(b)==8,len(a)==8,len(old)==26,len(new)==26,b[:2]==[0x54423245504f4348,1],a[:2]==b[:2],old[:2]==[0x4341524553545031,1],new[:2]==old[:2],a[5]==old[5],old[2]==1,old[24]==0,new[2]==0,new[24]==0,
            a[2]==b[2]+1,a[6]==b[6]+1,a[3]==row['new_execution_stamp_ns'],a[3]>old[6],row['new_audited_candidate_ns']>old[6],
            r.get('safe')is True,r.get('physical_rest')is True,r.get('e_M_sha256')==model_sha,r.get('latch_mono_ns')==old[5],
            0<=a[4]-r['decision_ns']<=10_000_000,0<=r['state_age_ns']<=50_000_000,r['physical_rest_dwell_ns']>=50_000_000,
            0<=a[4]-r['physics_checked_ns']<=200_000_000,math.isfinite(r['prediction_m']),r['prediction_m']>=.005,
            row['recovery_begin_mono_ns']>=old[5],row['recovery_end_mono_ns']>=row['recovery_begin_mono_ns']]
        if not all(checks):raise EvidenceError('Uncertified local recovery')
        event=dict(mono=int(row['recovery_end_mono_ns']),begin=int(row['recovery_begin_mono_ns']),predicate=int(old[4]),latch=int(old[5]),owner_floor=int(a[3]),epoch=int(a[2]),source=row)
        if rows and (event['mono']<=rows[-1]['mono']or b!=rows[-1]['source']['after_epoch']):raise EvidenceError('Recovery generation/time chain broken')
        rows.append(event)
    return rows

def inspect(rows,recoveries,folder,output_window=None,owner_cache=None):
    """Return actual old-owner violations; never turn unknown provenance safe.

Publication end is an upper time bound. All output producers use the same
mutex as predicate/latch writes, so an original publication cannot straddle a
successful stop operation without an actual old-output violation.
    """
    events=[(int(r['begin']),1,r)for r in rows]
    events.extend((r['mono'],0,r)for r in recoveries);events.sort(key=lambda x:(x[0],x[1]))
    negative=None;owner_floor=0;epoch=None;violations=[];unresolved=[];used=[]
    owner_cache={}if owner_cache is None else owner_cache
    for _,kind,row in events:
        if kind==0:
            if negative is None:continue # No negative in the caller's retained interval.
            if not negative['begin']<=row['predicate']<=negative['end']:raise EvidenceError('Recovery not bound to the active first predicate interval')
            negative=None;owner_floor=row['owner_floor'];epoch=row['epoch'];used.append(row['mono']);continue
        stage=int(row['stage']);source=int(row['kind'])
        if stage==9 and source==4:
            if negative is None:negative=dict(begin=int(row['begin']),end=int(row['end']),sim=int(row['sim']))
            continue
        if stage not in (2,3,4,6,7):continue
        if output_window is not None and not output_window[0]<=int(row['sim'])<=output_window[1]:continue
        if source==8 and negative is not None:unresolved.append(dict(stage=stage,begin=int(row['begin'])));continue
        if source!=1:continue
        owner=int(row['owner']);why=None
        if negative is not None and int(row['end'])>=negative['begin']:why='original_before_certified_recovery'
        elif epoch is not None:
            if owner<owner_floor:why='retired_owner_after_recovery'
            else:
                try:
                    key=(epoch,owner)
                    if key not in owner_cache:
                        r=json.loads((folder/'stop.latch.authorized_commits'/('owner_'+str(owner)+'.json')).read_text())
                        if r['epoch']!=epoch or r['execution_stamp_ns']!=owner or not r['serialized_sha256s']:why='new_owner_not_authorized'
                        else:owner_cache[key]=True
                except (OSError,ValueError,KeyError,TypeError):why='new_owner_authorization_missing'
        if why:violations.append(dict(reason=why,stage=stage,owner=owner,begin=int(row['begin']),end=int(row['end']),sim=int(row['sim']),negative=negative))
    return dict(passed=not violations and not unresolved,violations=violations,unresolved=unresolved,recoveries_used=used,active_negative=negative)
