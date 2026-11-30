"""Summarize authentic route-call records inside each registered task clock."""
from collections import Counter
import json
from pathlib import Path
import sys

from run_round8_regression import STUDY,load,save


def report(root):
    stage=root/STUDY/'612_round13'
    rows=[]
    for group in ('c','xf','route_diagnostic'):
        for attempts in sorted((stage/group/'attempts').glob('*.json')):
            for run in load(attempts):
                tag=run['tag']
                if not run.get('rtf'):continue
                clock=load(stage/group/'timing'/tag/'task_clock.json')
                arm=clock['arm_clock_ns']
                file=root/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/cdf_model_ab'/(tag+'_observation.jsonl')
                reasons=Counter();calls=Counter()
                if file.exists():
                    for line in file.open():
                        event=json.loads(line)
                        if event.get('stage')!='route_call_result':continue
                        fields=event['fields']; t=fields['ros_ns']
                        if arm<=t<arm+60_000_000_000:
                            reasons[fields['reason']]+=1
                            calls[fields['generator']+'.'+fields['method']]+=1
                rows.append(dict(tag=tag,group=run['group'],rtf=run['rtf'],valid=run['valid'],
                    strict_success=run['strict_success'],final_error_m=run['final_position_error_m'],
                    source_clock_ns=arm,route_calls=dict(calls),route_returns=dict(reasons)))
    save(stage/'route_results.json',rows)
    for row in rows:print(row['tag'],row['strict_success'],row['rtf'],row['route_returns'])


if __name__=='__main__':report(Path(sys.argv[1]))
