"""Replay the actual production scheduler on old measured velocity and task-attempt events."""
import argparse,subprocess
from pathlib import Path
import numpy as np
from round18_liveness import TAGS
from round18_protocol import stage,W
from run_round8_regression import STUDY,load,save,digest

def run(root):
    executable=Path('/tmp/care_round18_policy_replay')
    subprocess.run(['g++','-std=c++17','-I'+str(W/'src/egocentric_arm_planner/include'),str(Path(__file__).with_suffix('.cpp')),'-o',str(executable)],check=True)
    result=[]
    for tag in TAGS:
      old=root/STUDY/'612_round17';ta=load(old/'ta'/(tag+'.json'));meta=next(old.glob('*/metrics/'+tag+'/metrics.json'));clock=load(meta)['clock'];lo=clock['arm_clock_ns'];hi=lo+60_000_000_000
      with np.load(old/'floor'/tag/(tag+'_physical.npz')) as z:t=z['t_ns'];speed=abs(z['dq']).max(axis=1)
      actual_attempts=sorted(int(c['reference']['ros_ns']) for c in ta['cycles'] if c.get('reference'))
      # Test all ten relative phases of the native0.5sim s watchdog timer.
      phases=[]
      for offset in np.arange(0,.5,.05):
        ticks=lo+np.rint((np.arange(offset,60.,.5))*1e9).astype(np.int64);previous=lo-1;lines=[];quiet=[]
        for tick in ticks:
          j=max(0,int(np.searchsorted(t,tick,'right')-1));state=bool(speed[j]<=.01 and 0<=tick-t[j]<=200_000_000)
          seen=any(previous<a<=tick for a in actual_attempts);lines.append('%0.9f %d %d\n'%((tick-lo)/1e9,state,seen));quiet.append(state);previous=tick
        output=subprocess.check_output([str(executable)],input=''.join(lines),text=True)
        requests=[float(x) for x in output.split()];worst=0.;continuous=[]
        for tick,q in zip(ticks,quiet):
          relative=(tick-lo)/1e9
          if not q:continuous=[];continue
          continuous.append(relative)
          if relative-continuous[0]<1.:continue
          last=max([continuous[0]]+[x for x in requests if continuous[0]<=x<=relative]+[(a-lo)/1e9 for a in actual_attempts if continuous[0]<=(a-lo)/1e9<=relative])
          worst=max(worst,relative-last)
        phases.append(dict(timer_phase_s=float(offset),requests=requests,max_sampled_wait_s=worst))
      result.append(dict(tag=tag,phases=phases,policy_requests_within_15s=all(p['max_sampled_wait_s']<=1.5+1e-9 for p in phases)))
    value=dict(rows=result,production_header_sha256=digest(W/'src/egocentric_arm_planner/include/egocentric_arm_planner/liveness_task_policy.hpp'),
      passed=all(r['policy_requests_within_15s'] for r in result),
      scope='Actual C++ producer policy, measured velocity, recorded normal-reference generation and ten native timer phases. No old mode may suppress this producer.',
      limitations=['Counterfactual SCP, candidate-audit completion and resulting motion cannot be replayed from old events. Production safety/in-flight gates remain unchanged and are logged separately. Full a/b acceptance must be measured online; this replay certifies scheduling only.'])
    save(stage(root)/'lv/policy_replay.json',value);print('production policy replay',value['passed'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);a=p.parse_args();run(a.workspace)
