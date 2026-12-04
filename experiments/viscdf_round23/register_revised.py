"""Immutable revised task draw. Importing never starts a window."""
import json
import random
import time
from common import OUT, protocol, save, sha

def run():
    previous=OUT/'protocol.json'
    # Preserve the earlier specification/evidence; the new plan supersedes its
    # unfinished work, not its completed measurements or retained stop files.
    revised=protocol()
    revised['supersedes_protocol_sha256']=sha(previous)
    revision=OUT/'protocol_tb1_revision.json'
    if revision.exists():
        existing=json.loads(revision.read_text())
        if existing!=revised:raise RuntimeError('Revised protocol already pinned differently')
    else:save(revision,revised)
    excluded={'002','005','006','007','010','014','015'}
    population=[f'{n:03d}' for n in range(1,31) if f'{n:03d}' not in excluded]
    draw=random.Random(2026120423).sample(population,3)
    ho=[dict(case=c,scene='baseline',holdout='unseen task ID') for c in draw]
    ho += [dict(case=c,scene=s,holdout='weak: known start/goal, unseen layout') for c,s in
           [('005','detour_box'),('005','nonblocking_box'),('007','nonblocking_box'),('015','detour_box')]]
    rows=[dict(group='F0L-SAN',stack='F0L',case=c,scene='baseline' if c=='002' else 'nonblocking_box',repeat=1) for c in ('002','015')]
    rows += [dict(group='HO-F0L',stack='F0L',repeat=1,**r) for r in ho]
    rows += [dict(group='F+014',stack='Fplus',case='014',scene='baseline',repeat=i) for i in (1,2,3)]
    rows += [dict(group='DEV-F+',stack='Fplus',case=c,scene={'007':'detour_box','015':'nonblocking_box'}.get(c,'baseline'),repeat=1)
             for c in ('007','015','002','010','006','005')]
    for i,r in enumerate(rows):r.update(index=i,window_sim_s=60,seed=2026112620,
        model_payload_audit=(r['stack']=='F0L' and r['case']=='002'))
    registration=dict(seed=2026120423,algorithm='Python random.Random(seed).sample(sorted eligible IDs,3)',
        population=population,empty_draw_order=draw,HO=ho,rows=rows,formal_start_limit=20)
    target=OUT/'windows/preregistration_tb1.json'
    if target.exists():
        if json.loads(target.read_text())!=registration:raise RuntimeError('Never redraw registered tasks')
    else:save(target,registration)
    save(OUT/'revision_status.json',dict(revision='TB1 continuation',wall_ns=time.time_ns(),
        P1='code difference audit and logging qualification in progress',P2='not started',P3='not started',P4='not started',
        complete_replay='cancelled by user',B4='cancelled by user',V2='not approved, skipped',
        historical_A1prime='accepted; not rerun',formal_task_starts=0))
    print(json.dumps(registration,indent=2))

if __name__=='__main__':run()
