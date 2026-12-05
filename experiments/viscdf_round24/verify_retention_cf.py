"""Require exact CF recomputation and actual window/D4 replay before retirement."""
import json,sys
from round24_common import *
sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round23'))
from cf_tb1 import NEW

def project(value,shape):
    if isinstance(shape,dict):return {k:project(value[k],v) for k,v in shape.items()}
    if isinstance(shape,list):
        if len(value)!=len(shape):raise ValueError('Changed result length')
        return [project(a,b) for a,b in zip(value,shape)]
    return value

def run():
    allrows=[]
    for tag in NEW:
        packet=OUT/'retention_staging'/tag
        window=json.loads((packet/'window_replay.json').read_text());inputs=json.loads((packet/'packet_replay.json').read_text())
        original=json.loads((OUT/'CF_M'/tag/'result.json').read_text());replayed=json.loads((OUT/'CF_M_retention_replay'/tag/'result.json').read_text())
        checks={'window_and_D4':window['passed'],'CF_inputs_bitwise':inputs['passed'],'CF_M_summary':project(replayed,original)==original}
        for mode in original['modes']:
            name=mode['mode']+'_samples.json';old=json.loads((OUT/'CF_M'/tag/name).read_text());new=json.loads((OUT/'CF_M_retention_replay'/tag/name).read_text())
            checks['CF_M_samples_'+mode['mode']]=project(new,old)==old
        oldS=json.loads((OUT/'CF_S'/tag/'result_v3.json').read_text());newS=json.loads((OUT/'CF_S'/tag/'result_retention.json').read_text())
        checks['CF_S_every_trajectory']=newS==oldS
        result=dict(tag=tag,passed=all(checks.values()),checks=checks,irreversible_retirement_authorized_by_round24_plan=True,
            full_original_still_present=(R23/'windows'/tag/'native_original.zip').exists(),
            original_scope='Only this completed, reached and safe old F0L window. No XG/XD/round22 ZIP, model, D1/D2 or612 stop is in the retirement scope.')
        save(packet/'qualification.json',result);allrows.append(result)
        print('Retention qualification',tag,result['passed'],[k for k,v in checks.items() if not v],flush=True)
    save(OUT/'retention_staging/qualification.json',dict(passed=all(r['passed'] for r in allrows),rows=allrows))
    if not all(r['passed'] for r in allrows):raise RuntimeError('No retirement permitted')

if __name__=='__main__':run()
