"""AV-N waiting evidence, preserving planner attempts versus risk receipts."""
import csv,re
from collections import Counter
import numpy as np
from round25_common import *
from sensor_write_results import load as sensor_writes

def fields(s):return dict(re.findall(r'(?:^| )([A-Za-z_][A-Za-z_0-9]*)=([^ ]+)',s))

def run():
    rows=[]
    for file in sorted((R24/'windows').glob('c634avn*/result.json')):
        result=json.loads(file.read_text());folder=file.parent;tag=result['tag'];lo=result['clock']['arm_clock_ns'];hi=result['clock']['cutoff_ros_ns']
        raw=Path(result['raw_run_directory']);runtime=raw.parents[3];log=runtime/'logs/c5_5_vbc_gcdf_regime'/raw.parent.name/'run/controlled.log'
        phy=np.memmap(folder/'physics.bin',dtype=[('ns','<i8'),('state','<f8',(28,)),('contacts','<u4')],mode='r')
        selected=(phy['ns']>=lo)&(phy['ns']<=hi);times=phy['ns'][selected].copy();speed=np.max(abs(phy['state'][selected,7:14]),axis=1);waiting=speed<=.01
        def in_wait(ns):
            ns=np.asarray(ns);i=np.searchsorted(times,ns,side='right')-1;good=(i>=0)&(ns<=hi)&(ns>=lo)
            return good&waiting[np.maximum(i,0).clip(max=len(waiting)-1)]
        # Complete ROS header/message fragments; no wall->simulation guessing.
        text=log.read_text(errors='replace');messages=[]
        headers=list(re.finditer(r'\[(?:INFO|WARN|ERROR|DEBUG)\] \[[^,\]]+, ([0-9.]+)\]: ',text))
        for i,h in enumerate(headers):
            ns=round(float(h[1])*1e9)
            if lo<=ns<=hi:messages.append((ns,text[h.end():headers[i+1].start()if i+1<len(headers)else len(text)]))
        attempts=[];waiting_transitions=[];solved=[]
        for ns,message in messages:
            m=re.search(r'\[LocalSparseSCPPlanner\] plan ([0-9]+) started reason=([^ ]+)',message)
            if m:attempts.append(dict(plan_seq=int(m[1]),sim_ns=ns,reason=m[2],during_wait=bool(in_wait(ns))))
            if 'REPAIR waiting for visibility obligation'in message:waiting_transitions.append(dict(sim_ns=ns,during_wait=bool(in_wait(ns)),reason='waiting_visibility_obligation'))
            if '[LocalSparseSCPPlanner]'in message and 'event=scp_solved'in message:solved.append(dict(sim_ns=ns,fields=fields(message)))
        candidates=[]
        with(raw/'candidate_vbc_summary.csv').open()as f:
            for record in csv.DictReader(f):
                ns=int(record['%time'])
                if not bool(in_wait(ns)):continue
                s=','.join([record.get('field.data','')]+record.get(None,[]));a=fields(s)
                if a.get('has_violation')!='1':continue
                # The native selector's low-confidence geometry query is the
                # UNKNOWN authority. Keep its reason, source and identity.
                unknown=a.get('reason')=='selected_temporal_cluster'and float(a.get('confidence','1'))<=.5
                candidates.append(dict(sim_ns=ns,category='UNKNOWN'if unknown else'other',fields=a))
        sensor,receipt=sensor_writes(folder);mask=in_wait(sensor['write_ns']);writes=sensor[mask]
        # Count actual accepted writes separately from distinct cells. Rewriting
        # an already FREE cell is not claimed to discover new space.
        first={}
        for w in sensor:
            c=int(w['cell'])
            if c not in first:first[c]=int(w['write_ns'])
        first_wait=sum(lo<=ns<=hi and bool(in_wait(ns))for ns in first.values())
        rows.append(dict(tag=tag,case=result['case'],scene=result['scene'],wait_s=result['near_static_before_success_s'],
             SCP_attempts=len(attempts),SCP_attempts_during_wait=sum(r['during_wait']for r in attempts),attempts=attempts,
             SCP_solved_summary_records=len(solved),waiting_obligation_transitions=waiting_transitions,
             wait_UNKNOWN_risk_receipts=sum(r['category']=='UNKNOWN'for r in candidates),wait_other_risk_receipts=sum(r['category']=='other'for r in candidates),
             wait_risk_unique_source_trajectory_counts=dict(Counter(r['category']for r in{(x['fields'].get('trajectory_source'),x['fields'].get('trajectory_stamp_ns')):x for x in candidates}.values())),
             risk_receipts=candidates,actual_FREE_write_events_during_wait=len(writes),distinct_FREE_cells_written_during_wait=int(len(np.unique(writes['cell']))),
             cells_first_appearing_in_recorded_sensor_journal_during_wait=int(first_wait),
             free_write_scope='Accepted native FREE mutations, not bootstrap. First-in-journal is not a claim of first-ever UNKNOWN->FREE transition; repeated FREE writes are counted separately.',
             attempts_classification_scope='SCP solve attempts, solved summaries, UNKNOWN risk receipts and waiting-obligation transitions are separate counters. A selector receipt is not relabeled as a failed SCP solve; old log fragments do not provide a unique rejection-outcome join for every attempt.',
             result_sha256=sha(file),controlled_log_sha256=sha(log),candidate_csv_sha256=sha(raw/'candidate_vbc_summary.csv'),sensor_journals=receipt,
             original_observation_targets=result['observation_count']))
        del phy;print('AV-N wait evidence',tag,'attempts',len(attempts),'unknown receipts',rows[-1]['wait_UNKNOWN_risk_receipts'],'FREE writes',len(writes),flush=True)
    if len(rows)!=9:raise RuntimeError('Require fixed9 AV-N windows')
    save(OUT/'AW/results.json',dict(rows=rows,source_changed=False,
         interpretation='AV-N disables generation and publishes inactive/empty observation obligations. The unchanged F0 REPAIR path explicitly waits when no obligation exists and requests task-trajectory bootstrap. Logs show this liveness gate and retained UNKNOWN risk; these data do not prove no collision-free path exists, or that all no-active-observation planners must fail.',
         source_locations=dict(ablation='src/care_visibility_cdf/scripts/observation_ablation.py',repair_wait='src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp:4247')))

if __name__=='__main__':
    with allocation('Round25 AV-N wait-period evidence'):run()
