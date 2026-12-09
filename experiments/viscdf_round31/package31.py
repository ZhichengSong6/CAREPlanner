"""One-command v4 rebuild from retained evidence; unavailable results stay absent.

Original36 are recomputed by their original implementations into an isolated
writer tree. New tables aggregate retained observations, not new experiments.
Only category counts from sealed test geometry can enter these outputs.
"""
import argparse,collections
from common31 import *
HERE=Path(__file__).resolve().parent

def run(rebuild=True):
    if rebuild:
        from rebuild36_31 import run as old
        old()
    folder=OUT/'PKG/v4';folder.mkdir(parents=True,exist_ok=True);inputs={};outputs=[]
    def source(path):
        p=Path(path);inputs[str(p)]=dict(file=str(p),sha256=sha(p));return p
    def read(path):return json.loads(source(path).read_text())
    def table(name,value):
        p=folder/(name+'.json');save(p,value);outputs.append(dict(name=name,file=str(p),sha256=sha(p)))
    legacy=read(OUT/'PKG/recomputed_legacy36/manifest.json');assert legacy['qualified']and len(legacy['rows'])==36
    original=read(R30/'PKG/v3/manifest.json')
    for item in original['inputs']+original['outputs']:
        p=Path(item['file']);p=p if p.is_absolute()else WORKTREE/p;assert sha(source(p))==item['sha256']
    for item in legacy['rows']:
        p=source(item['file']);assert sha(p)==item['original_sha256'];table('legacy36/'+item['name'],json.loads(p.read_text()))
    table('guard_layer_comparison',read(OUT/'P1/guard_comparison.json'))
    development=read(OUT/'P1/search/actual_guard_development.json');rows=[]
    for r in development['rows']:
        accepted=[v for v in r['records']if v['qualified']]
        rows.append(dict(index=r['index'],category=r['category'],status=r['status'],accepted_witnesses=len(accepted),records=[dict(file=v['file'],sha256=v['sha256'],qualified=v['qualified'],result=v['result'])for v in r['records']]))
    table('full_guard_development',dict(rows=rows,online_path_input_forbidden=True,neural_knots_only_not_continuous_certificate=True))
    test=read(OUT/'P1/search/actual_guard_test_counts.json');source(OUT/'P1/search/actual_guard_test_sealed.zip');table('test_geometry_category_counts',test)
    table('V25',dict(status='用户取消，本轮未接入',model='V1',steering=read(OUT/'DR/user_steering.json'),offline_accuracy_table=None,bridge_windows=[],no_V25_results_invented=True))
    summaries=[];counts=collections.Counter()
    for p in sorted((OUT/'P3/rejection_truth').glob('*.json')):
        if p.name in('completed.json','rules.json'):continue
        value=read(p)
        if 'summary'not in value:continue
        summaries.append(value['summary']);counts.update(value['summary']['counts'])
        for r in value['rows']:
            assert r['classification']in('start_rejected','true_collision','voxel_inflation','learned_false_rejection','other')
    table('exact_rejection_attribution',dict(rows=summaries,counts=dict(counts),total=sum(counts.values()),priority_rules=read(OUT/'P3/rejection_truth/rules.json'),candidate_collisions_are_not_actual_contacts=True))
    table('causal_liveness',read(OUT/'P3/D3_D4_summary.json'));table('old19_motion_chronology',read(OUT/'P3/D3_motion_origin.json'))
    diagnostics=[]
    for p in sorted((OUT/'P3/closed_reviews').glob('*.json')):
        proof=read(p);tag=p.stem;r=read(OUT/'windows'/tag/'result.json');record=read(OUT/'windows'/tag/'record_qualification.json')
        assert proof['qualified']and record['qualified'];diagnostics.append(dict(tag=tag,result=r,qualification=record))
        packed=read(OUT/'compression29'/(tag+'.json'));source(packed['core']);source(Path(packed['core']).with_suffix('.replay.json'))
    table('diagnostic_windows',dict(rows=diagnostics,excluded_from_all_arrival_rates=True,equivalence=read(OUT/'P3/equivalence.json')))
    table('F1_interventions',dict(registration=read(OUT/'DR/F1_interventions_preregistered.json'),clarification=read(OUT/'DR/F1_preregistered_geometry_clarification.json'),scientific_identity=read(OUT/'F1/scientific_identity.json'),native_metric_replay=read(OUT/'F1/checks/native_metric.json')))
    active=read(OUT/'F1/active_build.json');native=read(active['manifest'])
    for rel,h in native['changed_sources'].items():assert sha(source(Path(native['source_tree'])/rel))==h
    for r in native['binaries'].values():assert sha(source(r['file']))==r['sha256']
    read(OUT/'F1/compiled.json')
    for p in sorted((OUT/'F1/checks').glob('*.json')):source(p)
    releases=[]
    for p in sorted((OUT/'F1/release_runs').glob('*/completed.json')):
        releases.append(dict(release_id=p.parent.name,completion=read(p)))
    stop=OUT/'F1/deployment_line_stop.json'
    table('F1_deployment',dict(completed_selfcheck_blocks=releases,current_stop=read(stop)if stop.exists()else None,
        approval=read(OUT/'DR/F1_user_reopen.json'),
        latest_auxiliary_repair=read(OUT/'DR/F1_missing_trace_receipt_repair.json')if(OUT/'DR/F1_missing_trace_receipt_repair.json').exists()else None,
        selfchecks_are_not_arrival_or_NOLEAK_evidence=True))
    validations=[]
    for p in sorted((OUT/'windows').glob('*/result.json')):
        r=read(p)
        if r.get('user_stack')=='F1':validations.append(r)
    table('F1_validation',dict(rows=validations,qualified_gate=(read(OUT/'F1/acceptance.json')if(OUT/'F1/acceptance.json').exists()else None),missing_if_empty='No formal F1 evaluation has completed; build/offline tests are not arrival evidence'))
    final=OUT/'DEVB/actual_guard_manifest.json'
    table('devB',read(final)if final.exists()else dict(status='生成仍在进行，尚无最终认证清单',design_sha256=sha(source(OUT/'DEVB/design.json')),evaluation_only=True))
    table('model_bridge',dict(status='按用户决定取消',formal_windows=0,selected_model='V1'))
    from draft31 import run as draft
    draft();table('test_amendment_draft',read(OUT/'P9/test_amendment_draft.json'))
    missing=[]
    if stop.exists():missing.append('F1 deployment line stopped; explicit user approval required before any further F1 launch')
    if not validations:missing.append('F1 formal dev-A/old9/dev-B results and acceptance unavailable')
    for key,expected in [('controls','P7/controls_qualification.json'),('EtP1','P7/EtP1_credibility.json')]:
        p=OUT/expected
        if not p.exists():missing.append(key+' not qualified or not executed')
    if not final.exists():missing.append('dev-B final joined/qualified corpus pending')
    missing.extend(['V25 and19-window bridge cancelled by user; all retained model evidence isV1','No test windows this round; amendment remains a draft requiring user approval'])
    table('completion',dict(status='Evidence snapshot; no unfinished experiment declared complete',missing=missing,all_original36_SHA_unchanged=True,no_test_windows=True))
    for p in sorted(HERE.glob('*.py')):source(p)
    for p in(HERE/'F1_source').rglob('*'):
        if p.is_file()and'__pycache__'not in p.parts:source(p)
    result=dict(version='v4',one_command='python3 experiments/viscdf_round31/package31.py',tables_recomputed=True,original36_table_SHA_matches=36,inputs=list(inputs.values()),outputs=outputs,missing=missing,source_sha256=sha(__file__),wall_ns=time.time_ns(),new_path_searches_or_live_windows_started_by_package=False,test_geometry_details_not_released=True,legacy_numeric_recompute_in_this_invocation=rebuild)
    save(folder/'manifest.json',result);print('PAPER_V4',len(outputs),'tables',len(inputs),'inputs',sha(folder/'manifest.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reuse-verified-legacy',action='store_true',help='Intermediate evidence snapshot only; final qualification requires default full recomputation');a=p.parse_args();run(not a.reuse_verified_legacy)
