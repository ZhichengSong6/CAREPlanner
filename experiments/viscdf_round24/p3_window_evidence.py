"""Deterministic TB2 window evidence, reusable by retention replay.

Counts local stop episodes, not repeated callbacks while an episode is latched.
Unrecovered episodes are explicitly right-censored. No seven-category labels
are invented: the user has accepted recording the lost definitions as an issue.
"""
import csv,json
import numpy as np
from round24_common import OUT,sha,save
from command_proof import WIRE
from tb2_recovery_proof import completed
from rehearsal_qualification import evaluation_us,percentile

def truth(v):return v is True or v=='true'
def apply(folder,result,controls):
    mode=result['stack']
    if mode not in('F+M','F+'):raise ValueError('TB2 mode required')
    if controls.get('CARE_BRAKE_AWARE_MONITOR')!='true'or controls.get('CARE_BRAKE_AWARE_SIGNOFF')!=str(mode=='F+').lower():raise RuntimeError('TB2 effective mode differs')
    model={r:sha(OUT/'TB2'/('e_'+r+'.json'))for r in('M','S')}
    if any(controls.get('CARE_TB2_'+r+'_SHA256')!=model[r]for r in model):raise RuntimeError('TB2 role identity differs')
    clock=result['clock'];lo=clock['arm_clock_ns'];hi=lo+60_000_000_000
    entries=[];accepted=0;checks=[]
    for p in sorted((folder/'brake_audit').glob('signoff_*.jsonl')):
        previous=0;pid=int(p.stem.rsplit('_',1)[1])
        for text in p.read_text().splitlines(keepends=True):
            if not text.endswith('\n'):raise RuntimeError('Incomplete TB2 signoff ledger')
            r=json.loads(text)
            if int(r['audit_sequence'])!=previous+1:raise RuntimeError('TB2 signoff sequence gap')
            previous=int(r['audit_sequence']);stage=r['stage'];role='M'if stage=='execution_audit'else'S'
            if r['parameter_sha256']!=model[role]or(mode=='F+M'and role=='S'):raise RuntimeError('TB2 consumer read wrong parameter role')
            for kind in('trajectory','grid'):
                key=kind+'_sha256'
                if key not in r:
                    if kind=='grid'and not truth(r['safe']):continue
                    raise RuntimeError('Accepted signoff lacks exact '+kind)
                source=folder/'brake_audit/snapshots'/(kind+'_'+r[key]+'.rosmsg')
                if sha(source)!=r[key]:raise RuntimeError('TB2 exact signed snapshot differs')
            if lo<=int(r['checked_at_ns'])<=hi:
                entries.append(r);accepted+=truth(r['safe'])
                checks.append(dict(audit_key=[pid,int(r['audit_sequence'])],stage=stage,sequence=int(r['audit_sequence']),trajectory_sha256=r['trajectory_sha256'],grid_sha256=r.get('grid_sha256'),map_version=r.get('map_version'),parameter_role=role,accepted=truth(r['safe'])))
    producer_files=sorted((folder/'command_audit').glob('commands_*.bin'))
    blocks=[np.fromfile(str(p),WIRE)for p in producer_files]
    if not blocks:raise RuntimeError('Missing actual TB2 emitter evidence')
    a=np.concatenate(blocks);a=a[np.argsort(a['begin'],kind='stable')]
    recoveries=completed(folder,model['M']);boundaries=[int(r['mono'])for r in recoveries]
    episodes={}
    for r in a[(a['stage']==9)&(a['kind']==4)]:
        # Pre-arm recovery remains in the provenance proof but not task counts.
        if not lo<=int(r['sim'])<=hi:continue
        generation=int(np.searchsorted(boundaries,int(r['begin']),side='right'))
        event=episodes.setdefault(generation,dict(predicate_sim_ns=int(r['sim']),predicate_begin_mono_ns=int(r['begin']),callbacks=0,predicate_records=[]))
        event['callbacks']+=1
        event['predicate_records'].append({k:int(r[k])for k in('pid','seq','begin','end','sim','owner','stage','kind')})
    results=[]
    for generation,event in sorted(episodes.items()):
        next_recovery=next((r for r in recoveries if r['mono']>=event['predicate_begin_mono_ns']),None)
        movement=None
        if next_recovery:
            rows=a[(a['stage']==2)&(a['kind']==1)&(a['begin']>=next_recovery['mono'])&(a['sim']<=hi)&(np.max(abs(a['v']),axis=1)>.0005)]
            if len(rows):movement=rows[np.argmin(rows['begin'])]
        event.update(generation=generation,recovered=movement is not None,recovery_s=None if movement is None else(int(movement['sim'])-event['predicate_sim_ns'])/1e9,recovery_certificate_mono_ns=None if next_recovery is None else next_recovery['mono'])
        results.append(event)
    durations=[r['recovery_s']for r in results if r['recovered']]
    native=__import__('pathlib').Path(result['raw_run_directory'])
    with(native/'candidate_vbc_summary.csv').open()as f:timings=percentile(evaluation_us(list(csv.DictReader(f))))
    signoffs=[r for r in entries if r['stage']!='execution_audit']
    result.update(S1_rejections=sum(not truth(r['safe'])for r in signoffs),monitor_brakes=len(results),monitor_mean_recovery_s=float(np.mean(durations))if durations else(0. if not results else None),
        monitor_recovered_episodes=len(durations),monitor_unrecovered_episodes=len(results)-len(durations),monitor_recovery_scope='First actual moving tracker output after a certified new-owner recovery. Mean is conditional on observed recoveries; remaining episodes are right-censored at window end.',
        signoff_timing_scope='Complete native candidate evaluator, includes F0 and TB2-S when enabled; isolated production Signoff::check timing is reported separately.',native_signoff_timing=timings,
        TB2_signed_snapshot_rows=len(entries),TB2_signed_snapshot_accepted=accepted,TB2_stop_episodes=results)
    if results:
        result['brake_categories']={str(k):None for k in range(1,8)}
        result['brake_category_scope']='Definitions1–7 are lost, as acknowledged by the user. Counts are unavailable; actual predicate records and raw negative receipts are preserved without inventing a mapping.'
    else:result.update(brake_categories={str(k):0 for k in range(1,8)},brake_category_scope='No TB2 stop episode during task interval; all seven category counts are zero.')
    causes=[];cause_sources=[]
    for name in('inline_monitor.jsonl','monitor.jsonl'):
        p=folder/'brake_audit'/name
        if not p.exists():continue
        cause_sources.append(dict(file=str(p.relative_to(folder)),sha256=sha(p)))
        for number,line in enumerate(p.read_text().splitlines(),1):
            row=json.loads(line);stamp=int(row.get('decision_ns',0))
            if lo<=stamp<=hi and not truth(row.get('safe')):causes.append(dict(source_file=str(p.relative_to(folder)),source_line=number,raw=row))
    for row in entries:
        if row['stage']=='execution_audit'and not truth(row['safe']):causes.append(dict(source='native_execution_audit',raw=row))
    raw_path=folder/'TB2_brake_raw_causes.json'
    save(raw_path,dict(episode_count=len(results),episodes=results,negative_receipts=causes,receipt_sources=cause_sources,
        producer_sources=[dict(file=str(p.relative_to(folder)),sha256=sha(p))for p in producer_files],
        scope='Every actual predicate callback is retained with original producer identity, clock and owner, alongside unmodified negative monitor/review receipts. No seven-class mapping or unique cause join is invented; a numeric unsafe prediction is retained even when the producer has no textual reason field.'))
    result['TB2_brake_raw_causes_sha256']=sha(raw_path)
    save(folder/'TB2_window_evidence.json',dict(mode=mode,snapshot_checks=checks,episodes=results,role_sha256=model,originals_proof=result['producer_proof'],native_signoff_timing=timings))
    return result
