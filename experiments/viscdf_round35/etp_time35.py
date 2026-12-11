"""Partition retained EtP simulation time and expose uninstrumented boundaries."""
import collections
import json
import zipfile

import numpy as np

from common35 import OUT, R34, read, save, sha

PHYSICS=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')])
NAMES=('hold','candidate_filter','gain_with_sampling','rank_dispatch','signoff_wait',
       'other_decision','explore_motion','goal_motion','unbound_motion')


def inspect(tag):
    packet=R34/'paper_windows/round34'/f'{tag}.zip'
    with zipfile.ZipFile(packet) as archive:
        result=json.loads(archive.read('window/result.json'))
        events=[json.loads(line) for line in archive.read('window/viscdf_audit/etp_progress.jsonl').splitlines()]
        physics=np.frombuffer(archive.read('window/physics.bin'),dtype=PHYSICS)
        raw_decisions=[json.loads(x) for x in archive.read('window/viscdf_audit/etp_decisions.jsonl').splitlines()]
    lo=result['clock']['arm_clock_ns']; hi=result['clock']['cutoff_ros_ns']
    active=physics[(physics['ns']>=lo)&(physics['ns']<hi)]
    if len(active)!=60000 or np.any(np.diff(active['ns'])!=1_000_000):
        raise RuntimeError('Incomplete EtP one-millisecond timeline '+tag)
    times=active['ns']
    bins=np.zeros(len(times),dtype=np.uint8)
    by=collections.defaultdict(list)
    for row in events:
        if row['sequence'] and row['kind'] not in ('actor_heartbeat',):
            by[row['sequence']].append(row)

    def fill(begin,end,category):
        a,b=np.searchsorted(times,[begin,end])
        bins[a:b]=NAMES.index(category)

    def known_interval(opening,closing,category):
        fill(opening['ros_ns'],closing['ros_ns'] if closing else hi,category)

    commitments=[]
    for group in by.values():
        start=next((r for r in group if r['kind']=='decision_started'),None)
        end=next((r for r in group if r['kind']=='decision_completed'),None)
        if start:
            known_interval(start,end,'other_decision')
        pending={}; last_candidate=None; ranking_seen=False
        for row in group:
            kind=row['kind']
            if kind=='candidate_batch_started':
                pending['gain']=row
            if kind=='gain_batch_completed' and 'gain' in pending:
                known_interval(pending.pop('gain'),row,'gain_with_sampling')
            if kind=='candidate_started':
                pending['candidate']=row
            if kind=='candidate_completed' and 'candidate' in pending:
                known_interval(pending.pop('candidate'),row,'candidate_filter')
                last_candidate=row
            if kind in ('goal_signoff_started','exploration_signoff_started'):
                phase=kind.split('_')[0]
                pending[phase]=row
                if phase=='exploration' and last_candidate and not ranking_seen:
                    known_interval(last_candidate,row,'rank_dispatch')
                    ranking_seen=True
            if kind in ('goal_signoff_completed','exploration_signoff_completed'):
                phase=kind.split('_')[0]
                if phase in pending:
                    known_interval(pending.pop(phase),row,'signoff_wait')
                receipt=row['receipt']
                stamp=(receipt.get('signoff_identity') or {}).get('execution_stamp_ns')
                if receipt.get('accepted') is True and stamp is not None:
                    commitments.append((int(stamp),phase))
        for key,row in pending.items():
            if end:
                continue
            known_interval(row,None,{'gain':'gain_with_sampling','candidate':'candidate_filter',
                                     'goal':'signoff_wait','exploration':'signoff_wait'}[key])

    overlap=np.max(np.abs(active['states'][:,7:14]),axis=1)>.01
    commits=sorted(set(commitments))
    if commits:
        owners=np.searchsorted([t for t,_ in commits],times,'right')-1
        for i, (_,phase) in enumerate(commits):
            bins[overlap&(owners==i)]=NAMES.index('explore_motion' if phase=='exploration' else 'goal_motion')
        bins[overlap&(owners<0)]=NAMES.index('unbound_motion')
    else:
        bins[overlap]=NAMES.index('unbound_motion')
    seconds={name:int((bins==i).sum())/1000 for i,name in enumerate(NAMES)}
    return dict(tag=tag,scene=result['generated_scene_index'],arrived=result['reached'],time_s=result['arrival_sim_s'],
                phase_seconds=seconds,expires_after_s=60,core_sha256=sha(packet),bound_native_executions=len(commits),
                branch_counts=dict(collections.Counter(x.get('action','censored') for x in raw_decisions)),
                comparison_scope='Simulation timestamps; actual motion over 0.01 rad/s takes precedence when computation overlaps. Unbound motion is reported. Post-reach hold remains in the 60 s window.',
                timing_limits='Batch timing includes random pose generation until gain completes. Candidate timings include its filters. Sorting and dispatch cannot be separated with retained events.')


def run():
    tags=[p.stem for p in sorted((R34/'ETP/metrics').glob('c642r34*.json'))]
    if len(tags)!=5:
        raise RuntimeError('The EtP development denominator changed')
    results=[inspect(tag) for tag in tags]
    implementation=('candidate_filter','gain_with_sampling','rank_dispatch','signoff_wait')
    dominated=[dict(tag=w['tag'],phase=name,seconds=w['phase_seconds'][name])
               for w in results for name in implementation if w['phase_seconds'][name]>30]
    save(OUT/'ETP/time_breakdown.json',dict(rows=results,over_half=dominated,
        decision='No measured implementation phase by itself occupies more than half a window' if not dominated else
                 'One or more measured implementation phases exceed half a window; combined substeps remain explicitly labeled'))
    print('R35 EtP partition',[(w['scene'],w['phase_seconds']) for w in results],flush=True)


if __name__=='__main__':
    run()
