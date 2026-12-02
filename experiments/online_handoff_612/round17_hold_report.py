"""Replay retained Fv liveness ticks through the actual C++ retry scheduler."""
import json,re,subprocess
from pathlib import Path
from round17_protocol import W,stage,sha
from run_round8_regression import STUDY,load,save


def run(root):
    out=stage(root)/'hold';out.mkdir(exist_ok=True)
    source=W/'experiments/online_handoff_612/round17_hold_replay.cpp';binary=out/'scheduler_replay'
    subprocess.run(['c++','-std=c++17','-O2','-I'+str(W/'src/egocentric_arm_planner/include'),str(source),'-o',str(binary)],check=True)
    results=[]
    for n in (1,2,3):
        tag='c626fv014e'+str(n);file=root/STUDY/'612_round16/passive'/tag/'native_events.jsonl'
        events=[json.loads(s) for s in file.open()];ticks=[];terminals=[]
        for event in events:
            text=event['text']
            if '[NAMED_FAILURE_TERMINAL]' in text:terminals.append(event)
            if '[F1_LIVENESS]' not in text:continue
            fields=dict(re.findall(r'(\w+)=([^ ]+)',text))
            held=(fields.get('holding')=='1' and fields.get('outside')=='1' and fields.get('plan_running')=='0' and fields.get('plan_requested')=='0')
            ticks.append((int(fields['ros_ns'])*1e-9,int(fields.get('goal',1)),held,fields.get('measured')=='1' and fields.get('tracker_fresh')=='1',0))
        text=''.join('%0.9f %d %d %d %d\n'%x for x in ticks)
        attempts=[float(s.split()[0]) for s in subprocess.check_output([str(binary)],input=text,text=True).splitlines()]
        gaps=[];start=None;stop=None
        for t,g,held,fresh,rev in ticks:
            if held:
                if start is None:start=t
                stop=t
            elif start is not None:
                a=[start]+[x for x in attempts if start<=x<=stop]+[stop];gaps.extend(b-a for a,b in zip(a,a[1:]));start=None
        if start is not None:
            a=[start]+[x for x in attempts if start<=x<=stop]+[stop];gaps.extend(b-a for a,b in zip(a,a[1:]))
        maximum=max(gaps,default=0.)
        results.append(dict(tag=tag,source_sha256=sha(file),ticks=len(ticks),retry_attempts=len(attempts),attempt_sim_s=attempts,
            maximum_no_retry_hold_s=maximum,passed=maximum<=5.,original_terminal_events=terminals,
            evidence_revision_available=False,scope='Actual retained liveness input ticks through production C++ scheduling object. New FREE wakes disabled conservatively because old revision counters absent; retry request outcomes are not simulated.'))
    save(out/'historical_scheduler_replay.json',dict(windows=results,passed=all(r['passed'] for r in results),
         source_sha256=sha(source),header_sha256=sha(W/'src/egocentric_arm_planner/include/egocentric_arm_planner/hold_reentry.hpp')))
    print([(r['tag'],r['retry_attempts'],r['maximum_no_retry_hold_s']) for r in results])

if __name__=='__main__':run(Path('/home/zhicheng/Project/CAREPlanner'))
