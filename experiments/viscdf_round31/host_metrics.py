"""RTF from recorded clock pairs and retrospective registered-work overlap."""
import csv
import numpy as np
from round26_common import *

RTF_DEFINITION=dict(interval_sim_s=1.,bins=60,
    method='Fixed1s simulated-time bins from task arm to60s cutoff. Interpolate monotonic wall time between recorded enclosing /clock pairs. Target60 bins; report observed complete-bin count, median/minimum and observed-bin aggregate. Never extrapolate an unrecorded final tick.',
    no_raw_adjacent_tick_minimum=True)

def rtf_from_csv(text,clock):
    rows=list(csv.DictReader(text.splitlines()))
    known={int(r['clock_ns']):int(r['monotonic_ns']) for r in rows}
    for r in clock.get('cutoff_bracket',[]):known.setdefault(int(r[0]),int(r[1]))
    pairs=np.asarray(sorted(known.items()),np.int64)
    if len(pairs)<2 or np.any(np.diff(pairs[:,0])<=0)or np.any(np.diff(pairs[:,1])<=0):
        raise RuntimeError('Clock-pair sequence is not strictly increasing')
    lo=int(clock['arm_clock_ns']);hi=lo+60_000_000_000
    if pairs[0,0]>lo:raise RuntimeError('Clock does not bracket task arm')
    edges=np.arange(61,dtype=np.int64)*1_000_000_000+lo
    edges=edges[edges<=pairs[-1,0]]
    if len(edges)<2:raise RuntimeError('No complete1s RTF bin')
    base_sim=int(pairs[0,0]);base_wall=int(pairs[0,1])
    wall=np.interp((edges-base_sim).astype(float),(pairs[:,0]-base_sim).astype(float),(pairs[:,1]-base_wall).astype(float))
    seconds=np.diff(wall)*1e-9
    if np.any(seconds<=0):raise RuntimeError('Nonpositive wall-time bin')
    values=1./seconds
    return dict(definition=RTF_DEFINITION,median=float(np.median(values)),minimum=float(values.min()),
        complete_bins=len(values),missing_final_clock_ns=max(0,hi-int(pairs[-1,0])),
        observed_bin_aggregate=float(len(values)/((wall[-1]-wall[0])*1e-9)),per_sim_second=values.tolist(),
        clock_pairs=len(pairs),original_reported_overall=clock.get('rtf'))

def retrospective():
    immutable(OUT/'HOST/RTF_registration.json',RTF_DEFINITION)
    starts=[json.loads(l)for l in(R25/'windows/starts.jsonl').open()]
    windows=[]
    for row in starts:
        f=R25/'windows'/row['tag'];cls=f/'launch_classification.json'
        if not cls.exists()or json.loads(cls.read_text())['category']!='formal':continue
        returned=json.loads((f/'launch_return.json').read_text())
        windows.append((row['tag'],int(row['wall_ns']),int(returned['wall_ns'])))
    if len(windows)!=27:raise RuntimeError('Expected27 previous formal windows')
    intervals=[]
    for p in(R25/'host_allocations').glob('*.json'):
        d=json.loads(p.read_text());began=int(p.stem);ended=d.get('ended_wall_ns')
        if d['role']=='Gazebo':continue
        intervals.append(dict(source=str(p),role=d['role'],began=began,
            ended=time.time_ns()if ended is None else ended,open_receipt=ended is None))
    batches=[]
    for p in(R25/'offline_batches').glob('*/lease.json'):
        d=json.loads(p.read_text());end=p.parent/'lease_ended.json'
        ended=json.loads(end.read_text())['ended_wall_ns']if end.exists()else time.time_ns()
        batches.append(dict(source=str(p),began=int(p.parent.name),ended=ended))
    rows=[]
    for tag,lo,hi in windows:
        timing=R25/'windows/timing'/tag;clock=json.loads((timing/'task_clock.json').read_text())
        overlap=[r for r in intervals if r['began']<hi and r['ended']>lo]
        batch_overlap=[r for r in batches if r['began']<hi and r['ended']>lo]
        rows.append(dict(tag=tag,launch_wall_ns=lo,launch_return_wall_ns=hi,
            registered_offline_overlaps=overlap,combined_GEN_TB_batch_overlaps=batch_overlap,
            registered_offline_overlap=bool(overlap or batch_overlap),
            rtf=rtf_from_csv((timing/'clock_pairs.csv').read_text(),clock),
            historical_other_background_processes='No continuous all-host process census retained; do not infer absence of unregistered work from lease records.'))
    save(OUT/'HOST/round25_backfill.json',dict(rows=rows,
        registered_interval_scope='Whole launch through launcher return, wider than60s armed window; original immutable host leases and identified batch leases, not an assumption from current processes.',
        background_absence_proven_for_unregistered_processes=False))
    for row in rows:print(row['tag'],row['registered_offline_overlap'],
        'RTF median/min',round(row['rtf']['median'],6),round(row['rtf']['minimum'],6))

if __name__=='__main__':retrospective()
