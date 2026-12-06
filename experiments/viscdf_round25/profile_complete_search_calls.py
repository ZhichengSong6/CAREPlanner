"""Direct serial API counts; old concurrent-window intervals are not call IDs."""
import numpy as np
from round25_common import *
from view_quality import Policy,FrozenMap

def run():
    import torch
    from a1_oracle import Oracle
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    os.environ.update(CARE_AV_RANDOM_VIEW='false',CARE_AV_ANALYTIC_SCORE='true',CARE_VISCDF_AUDIT_LOG='false',CARE_VISCDF_ONLY_VIEW_SEARCH='false',
        CARE_TASK_FIRST_RESEARCH='true',CARE_COMPLETION_PRUNE_ENABLED='true',CARE_OBSERVATION_SELECTOR='observation',CARE_REPAIR_UNKNOWN_SOFT='true')
    oracle=Oracle();policy=Policy('A',oracle.limits);full=policy.runtime.model.full_model
    counter={};sensor={'calls':0,'point_heads':0}
    for name in('forward','forward_union','forward_sensors','forward_sensor'):
        original=getattr(full,name)
        def measured(*args,_name=name,_original=original,**kw):
            counter[_name]=counter.get(_name,0)+1
            return _original(*args,**kw)
        setattr(full,name,measured)
    native=full._value_sensor
    def measured_sensor(*args,**kw):
        sensor['calls']+=1;sensor['point_heads']+=len(args[0]);return native(*args,**kw)
    full._value_sensor=measured_sensor;rows=[]
    for state in json.loads((OUT/'VQ/states.json').read_text())['rows']:
        if state['stack']!='AV-A'or not state['restorable']:continue
        counter.clear();sensor.update(calls=0,point_heads=0)
        result=policy.propose(state,FrozenMap(state));old=json.loads((OUT/'VQ/proposals'/state['id']/'A.json').read_text())
        rows.append(dict(state=state['id'],API_calls=dict(counter),total_API_calls=sum(counter.values()),
            native_sensor_score_calls=sensor['calls'],native_point_head_evaluations=sensor['point_heads'],
            full_search_wall_s=result['wall_s'],full_filter_calls=result['filter_calls'],
            proposal_q_bitwise_equal=bool(np.array_equal(result['q'],old['proposal']['q'])),
            scalar_fallback=result['scalar_fallback']))
        print('Direct serial A call count',state['id'],rows[-1],flush=True)
    if len(rows)!=6:raise RuntimeError('Require all6 separate AV-A states')
    save(OUT/'AP/frozen_complete_search_calls.json',dict(rows=rows,source_sha256=sha(__file__),
        analytic_model_source_sha256=sha(WORKTREE/'src/care_visibility_cdf/scripts/analytic_view_score.py'),
        optimization_performed=False,scope='Direct counter wrappers on the outer model APIs and native per-sensor score. Six fixed frozen states; single search caller; no concurrent frontier-guidance callbacks.',
        legacy_online_count_scope='Original queries counted inside a logged search interval can include concurrent frontier-guidance calls. They are interval counts, not a uniquely identified per-caller call count. This serial measurement supplies actual complete-search counts.'))

if __name__=='__main__':
    with allocation('Round25 serial complete analytic-search API counts'):run()
