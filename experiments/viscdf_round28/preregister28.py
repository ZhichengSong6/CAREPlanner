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
    if not(OUT/'PREREG/analysis_contract.json').exists():
        save(OUT/'PREREG/status.json',dict(qualified=False,order_sha256=sha(target),
            reason='Final literal-plan analysis and stop-scope attachment not yet frozen'))
    print('Test order written',len(rows),'rows; final contract pending clarification',flush=True)

def finalize_from_literal_plan():
    order=OUT/'PREREG/test_order.json';design=json.loads(order.read_text())
    if(OUT/'windows/starts.jsonl').exists()and(OUT/'windows/starts.jsonl').read_text().strip():
        raise RuntimeError('Final registration must precede every task/rehearsal start')
    overlap=json.loads((R27/'revision_C/OFF/task_overlap.json').read_text())
    sensitivity=[r['scene']for r in overlap['rows']if r['split']=='test'and not r['same_pairs']]
    assert len(sensitivity)==24 and len(design['rows'])==116
    contract=dict(round=28,frozen_wall_ns=time.time_ns(),order_file=str(order),order_sha256=sha(order),
        scene_manifest_sha256=sha(OUT/'GEN/final_manifest.json'),sensitivity_scene_ids=sensitivity,
        authority='Literal Round28 plan section7: primaryF0L/AV-R; two secondary comparisons withHolm. Section0.6 modifies further-launch policy, does not disable braking or current-window termination.',
        no_user_reply_fabricated=True,earlier_questions_resolved_by_plan_text=True,
        primary_time=dict(comparison='AV-R/F0L',CI='Scene bootstrap10000 percentile95%',seed=2026112620,
            test='Two-sided Wilcoxon29 scene pairs',p_adjustment='none',alpha=.05,
            faster_claim='CI lower bound>1 AND rawWilcoxon p<.05; upper bound<1 means slower; otherwise speed claim not significant'),
        secondary_time=dict(comparisons=['EtP/F0L','AV-RG/F0L'],adjustment='Holm over these2 Wilcoxon p-values'),
        arrival=dict(interval='95%Wilson',test='Paired exactMcNemar',primary_adjustment='none',
            secondary_adjustment='Holm over the2 secondary exactMcNemar p-values, a separate reachability outcome family; publish raw and adjusted values and family membership'),
        other_metrics=design['other'],unreached_sim_s=60,bootstrap_replicates=10000,
        stop_scope=dict(contact='Immediately brake/end current window and forbid all later launches; report',
            other_global_safety='Brake/end current window and retain full raw and stop event; no automatic round-wide launch ban solely from non-contact event',
            old_safety_markers='Never clear or move any inherited safety stop, including612',
            deployment_stop='P0 repeated-root-cause line stop remains independently binding; no new launch authorized by this attachment'),
        remaining_gates_required=True,EtP_qualified_version='Must be appended as a separately hashed eligibility record before P5; v13 offline audit is not eligibility',
        supersedes='Only unresolvedHolm placeholder in original order metadata;116 rows/order seed and all frozen scientific settings unchanged')
    target=OUT/'PREREG/analysis_contract.json'
    if target.exists():
        contract['frozen_wall_ns']=json.loads(target.read_text())['frozen_wall_ns']
    immutable(target,contract)
    save(OUT/'PREREG/status.json',dict(qualified=True,order_sha256=sha(order),analysis_contract_sha256=sha(target),
        task_starts_before_freeze=0,does_not_authorize_launch=True))
    save(OUT/'DR/PREREG_literal_plan_resolution.json',dict(wall_ns=time.time_ns(),contract_sha256=sha(target),
        actual_user_answer_received=False,reason='Original plan already specifies primary versus secondaryHolm and contact-only further-launch ban; no additional approval inferred from elapsed time',
        deployment_line_stop_unchanged=True))
    print('Full test contract frozen before any task/rehearsal; order unchanged',sha(target),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--finalize-from-plan',action='store_true');a=p.parse_args()
    finalize_from_literal_plan()if a.finalize_from_plan else initialize()
