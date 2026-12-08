"""Immutable test order and analysis contract before any new task window."""
import numpy as np
from round26_common import *

def initialize():
    source=OUT/'GEN/final_manifest.json';corpus=json.loads(source.read_text())
    tests=[s for s in corpus['scenes']if s['split']=='test']
    assert len(tests)==29 and all(s['index']!=15 for s in tests)
    rng=np.random.RandomState(2026112620);rows=[]
    for scene in tests:
        for mode in rng.permutation(['F0L','AV-R','AV-RG','EtP']).tolist():
            rows.append(dict(index=len(rows),scene=scene['index'],mode=mode,case=scene['case'],category=scene['category']))
    design=dict(round=28,created_wall_ns=time.time_ns(),scene_manifest_sha256=sha(source),
        scene_ids=[s['index']for s in tests],rows=rows,order_seed=2026112620,
        task_seed=2026112620,window_sim_s=60,primary=['F0L','AV-R'],secondary=[['F0L','EtP'],['F0L','AV-RG']],
        time=dict(unit='simulation seconds',unreached=60,ratio='comparison/F0L',geometric_mean_ratio=True,
            bootstrap_level='scene',bootstrap_replicates=10000,bootstrap_seed=2026112620,confidence=.95,
            Wilcoxon=dict(n=29,two_sided=True,alpha=.05)),
        arrival=dict(interval='Wilson95%',paired_test='McNemar exact'),
        other=['3s visibility with window-cluster bootstrap','cumulative waiting','decision wall time','arm-to-arrival wall time','RTF','d_min/global stops/contact'],
        sensitivity=dict(exclude_same_start_goal_as_nine_tasks=True,expected_scenes=24),
        failure_policy=dict(max_retries_per_window=2,stop_if_any_group_facility_failures_above=3),
        no_test_build_or_parameter_changes=True,contact_stops_all_launches=True,
        Holm_scope='PENDING_USER_REPLY',primary_conclusion='CI excludes1 AND Wilcoxon p<.05; otherwise not significant',
        production_manifests={m:sha(OUT/'c'/('native_'+m+'_scope2.json'))for m in['F0L','AV-R','AV-RG']},
        EtP_qualified_build_appended_later=True)
    target=OUT/'PREREG/test_order.json';target.parent.mkdir(exist_ok=True)
    if target.exists():
        prior=json.loads(target.read_text());design['created_wall_ns']=prior['created_wall_ns']
        if prior!=design:raise RuntimeError('Immutable test order changed')
    else:save(target,design)
    save(OUT/'PREREG/status.json',dict(qualified=False,order_sha256=sha(target),
        reason='Holm family and revised safety-stop scope await user clarification; no new window allowed'))
    print('Test order written',len(rows),'rows; final contract pending clarification',flush=True)

if __name__=='__main__':initialize()
