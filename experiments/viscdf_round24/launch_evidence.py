"""Producer evidence and continuation2 accounting; never changes a stop."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from round24_common import OUT,ROOT,sha,save
from command_proof import WIRE

def assess(tag,rehearsal=False):
    folder=OUT/'windows'/tag
    prepared=json.loads((folder/'prepared.json').read_text())
    private=Path(prepared['folder'])
    journal=folder/'arm_events.jsonl'
    clock=OUT/'windows/timing'/tag/'task_clock.json'
    source_log=private/'baseline/fixed/runtime/logs/c5_5_vbc_gcdf_regime'/('phase_e_goal_'+prepared['window']['case']+'_live_'+tag)/'common_runner.log'
    arm_ns=None;arm_count=0;arm_evidence=[]
    if journal.exists():
        events=[json.loads(l) for l in journal.read_text().splitlines()]
        emitted=[r for r in events if r['event']=='arm_emitted']
        arm_count=len(emitted);arm_ns=min((r['sim_ns'] for r in emitted),default=None)
        arm_evidence.append(dict(file=str(journal),sha256=sha(journal),source='producer arm journal'))
    elif source_log.exists():
        # Historical watcher prints this exact line only after publish returns.
        arm_count=source_log.read_text(errors='replace').count('[GOAL WATCH] armed after measured q and recorder readiness')
        if arm_count:
            if not clock.exists():raise RuntimeError('Historical arm lacks clock evidence')
            arm_ns=json.loads(clock.read_text())['arm_clock_ns']
        arm_evidence.append(dict(file=str(source_log),sha256=sha(source_log),source='historical producer stdout after actual arm publication'))
    elif (private/'supervisor.log').exists():
        raise RuntimeError('Runner started but arm producer evidence is missing')
    commands=[];files=[]
    for file in sorted((folder/'command_audit').glob('commands_*.bin')):
        if file.stat().st_size%WIRE.itemsize:raise RuntimeError('Incomplete emitter row '+str(file))
        r=np.fromfile(file,dtype=WIRE)
        if len(r) and (r['seq'][0]!=1 or np.any(np.diff(r['seq'].astype(np.int64))!=1) or np.any(r['end']<r['begin'])):
            raise RuntimeError('Emitter sequence/interval invalid '+str(file))
        commands.append(r);files.append(dict(file=str(file),sha256=sha(file),records=len(r)))
    all_rows=np.concatenate(commands) if commands else np.empty(0,WIRE)
    tracker=all_rows[all_rows['stage']==2]
    post=tracker[tracker['sim']>=arm_ns] if arm_ns is not None else tracker[:0]
    motion=int(np.count_nonzero(post['kind']==1))
    if arm_count and not len(tracker):raise RuntimeError('Actual arm has no tracker producer evidence')
    if not arm_count and np.any(tracker['kind']==1):raise RuntimeError('Motion before benchmark arm')
    if rehearsal:category='rehearsal'
    else:category='formal' if arm_count and motion else 'non_motion'
    result=dict(tag=tag,task=prepared['window']['case'],arm_count=arm_count,arm_sim_ns=arm_ns,
        planner_motion_commands_after_arm=motion,post_arm_tracker_kinds={str(k):int(v) for k,v in Counter(post['kind'].tolist()).items()},
        negative_decisions=int(np.count_nonzero((all_rows['stage']==9)&(all_rows['kind']==4))),
        tracker_original_outputs_total=int(np.count_nonzero(tracker['kind']==1)),category=category,
        rehearsal=rehearsal,charged_non_motion=category!='formal',producer_files=files,arm_evidence=arm_evidence,
        motion_definition='Active committed-trajectory joint command at actual tracker producer, stage2/kind1; brake(kind2) and hold(kind3) are separately reported, never counted as planner motion. No numerical velocity threshold.',
        source_chain='local SCP/signoff/commit -> tracker ->100Hz limiter -> stock ->writeSim',
        ended=True)
    save(folder/'launch_classification.json',result);return result

def counts():
    rows=[]
    ledger=OUT/'windows/starts.jsonl'
    starts=[json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
    for row in starts:
        file=OUT/'windows'/row['tag']/'launch_classification.json'
        if file.exists():r=json.loads(file.read_text())
        else:r=dict(tag=row['tag'],category='pending',rehearsal=row.get('rehearsal',False))
        rows.append(r)
    return dict(formal=sum(r['category']=='formal' for r in rows),
        non_motion=sum(r['category'] in ('non_motion','rehearsal') for r in rows),
        rehearsals=sum(bool(r.get('rehearsal')) for r in rows),pending=sum(r['category']=='pending' for r in rows),rows=rows)

if __name__=='__main__':
    for tag in ('c633lsan002e1','c633lsan002e1retry1','c633lsan002e1retry2'):
        r=assess(tag);print(r['tag'],r['arm_count'],r['planner_motion_commands_after_arm'],r['post_arm_tracker_kinds'],r['category'])
    c=counts();save(OUT/'LC/current.json',c);print('formal/non_motion',c['formal'],c['non_motion'])
