"""Offline interval-contract fixtures and same-record component timing."""
import ast,sys,time
import numpy as np
from round26_common import *
from host_control import paused_GEN
from command_proof import WIRE
from vector_command_history import CommandHistory

def reference(rows,negative=None):
    events=set()
    for row in sorted(rows,key=lambda r:int(r['begin'])):
        if row['stage']==9 and row['kind']==4:
            if negative is None:negative=dict(mono=int(row['begin']),sim=int(row['sim']))
        elif negative is not None and row['end']>=negative['mono']:
            if row['stage']==2 and row['kind']==1:events.add('original_output_after_predicted_h')
            elif row['stage']in(3,4,6,7)and row['kind']==8 and np.any(row['v']):events.add('forwarded_source_unresolved_after_negative')
    return negative,events

def run():
    rng=np.random.RandomState(2026120726)
    for number in range(3000):
        n=int(rng.randint(1,45));rows=np.zeros(n,WIRE);rows['seq']=np.arange(1,n+1)
        rows['stage']=rng.choice([2,3,4,5,6,7,9],n);rows['kind']=rng.choice([1,2,3,4,8],n)
        rows['begin']=rng.randint(0,1000,n);rows['end']=rows['begin']+rng.randint(0,100,n)
        rows['sim']=rows['begin'];rows['v']=rng.choice([0.,1.],(n,7))
        vector=CommandHistory(WIRE)
        for part in np.array_split(rows,4):vector.update(part,0)
        negative,actual=vector.update([],0)
        expected_negative,first=reference(rows);_,second=reference(rows,expected_negative)
        if negative!=expected_negative or {e['reason']for e in actual}!=first|second:
            raise RuntimeError('Publication interval contract differs at fixture'+str(number))
    # Delayed arrival must be checked once even when older than the2s cache.
    late=np.zeros(2,WIRE);late['stage']=[9,2];late['kind']=[4,1]
    late['begin']=[10,20];late['end']=[11,21];late['sim']=[10,20]
    _,late_events=CommandHistory(WIRE).update(late,10_000)
    if not any(r['reason']=='original_output_after_predicted_h'for r in late_events):raise RuntimeError('Late record lost')
    old=ast.parse((WORKTREE/'experiments/viscdf_round25/window_supervisor.py').read_text())
    new=ast.parse((WORKTREE/'experiments/viscdf_round28/window_supervisor.py').read_text())
    def threshold(tree,value):
        return [ast.dump(n,include_attributes=False)for n in ast.walk(tree)if isinstance(n,ast.Compare)and
            any(isinstance(v,ast.Constant)and v.value==value for v in ast.walk(n))]
    for value in(.005,200_000_000,80_000_000):
        if threshold(old,value)!=threshold(new,value):raise RuntimeError('Safety threshold predicate changed')
    folder=OUT/'windows/c636ra002e2retry1';parts=[np.fromfile(p,WIRE)for p in sorted((folder/'command_audit').glob('commands_*.bin'))]
    data=np.concatenate(parts);data=data[np.argsort(data['begin'],kind='stable')]
    old_times=[];new_times=[];recent=[];v=CommandHistory(WIRE);negative=None
    for part in np.array_split(data,160):
        if not len(part):continue
        cutoff=int(part['end'].max())-2_000_000_000
        start=time.perf_counter_ns();recent.extend(part.copy());recent=[r for r in recent if r['end']>=cutoff]
        recent.sort(key=lambda r:int(r['begin']));negative,events=reference(recent,negative)
        old_times.append((time.perf_counter_ns()-start)/1e6)
        start=time.perf_counter_ns();nv,ne=v.update(part,cutoff);new_times.append((time.perf_counter_ns()-start)/1e6)
        if events or ne or negative!=nv:raise RuntimeError('Actual no-negative window differs')
    timing=lambda x:dict(p50_ms=float(np.percentile(x,50)),p99_ms=float(np.percentile(x,99)),max_ms=max(x))
    save(OUT/'checks/vector_supervisor.json',dict(passed=True,synthetic_interval_cases=3000,late_records_checked=True,
        safety_threshold_predicates_identical=True,actual_record_count=len(data),actual_chunks=len(old_times),
        Python_history=timing(old_times),vector_history=timing(new_times),
        scope='Passive command-history component on identical actual records, not a whole-supervisor or live-window latency guarantee.',
        source_sha256=sha(WORKTREE/'experiments/viscdf_round28/vector_command_history.py'),new_physical_trials=0))
    print('Vector supervisor checks PASS;',timing(old_times),timing(new_times),flush=True)

if __name__=='__main__':
    with paused_GEN('Offline same-record supervisor checks; no Gazebo'):
        with allocation('Publication-interval fixtures and same-record component timing'):run()
