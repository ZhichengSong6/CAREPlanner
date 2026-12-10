"""Close existing dev-B generation and endpoint audit, without new work/paths.

Only endpoint pairs of old scenes are read for the explicitly required dedup.
No per-test geometry, planner, model, simulator or witness-as-planner input.
"""
import collections
import numpy as np
from common31 import *

def run(register=None):
    base=OUT/'DEVB';inputs={}
    def source(path):
        p=Path(path);inputs[str(p)]=dict(file=str(p),sha256=sha(p))
        if register:register(p)
        return p
    def read(path):return json.loads(source(path).read_text())
    design=read(base/'design.json');final=base/'final_manifest.json';post=base/'postprocessing.json'
    if not final.exists()or read(post).get('status')!='complete':
        return dict(status='generator_or_registered_postprocessor_pending',raw_accepted=len(list((base/'accepted').glob('*.json'))),final_evaluation_corpus_not_yet_declared=True,inputs=list(inputs.values()))
    raw=read(final);qualified=read(base/'actual_guard_manifest.json');assert raw['all_children_joined']and qualified['all_children_joined']
    for r in design['generator_sources']:assert sha(source(r['file']))==r['sha256'],'Registered generator changed'
    from devb31 import TASKS
    assert sha(source(TASKS))==design['task_sha256'];tasks=read(TASKS)['cases']
    known=[]
    for scene in read(R29/'GEN/final_manifest.json')['scenes']:
        with np.load(source(scene['native50_path_file']))as z:known.append((z['q0'].copy(),z['qgoal'].copy()))
    # Audit the broader historical development set, including006/010/014.
    # This does not change the frozen generator's case/seed sequence or budget.
    old_cases=[2,5,6,7,10,14,15,19,22,25]
    for i in old_cases:known.append((np.asarray(tasks[i]['initial_q']),np.asarray(tasks[i]['terminal_best_q'])))
    accepted=[];duplicates=[];seen=[];tolerance=design['estimate']['case_pair_comparison_tolerance_rad']
    assert tolerance==1e-10
    for original in sorted(qualified['scenes'],key=lambda s:s['slot']):
        p=source(original['native50_path_file']);assert sha(p)==original['native50_path_sha256']
        with np.load(p)as z:q=z['q'].copy()
        a,b=q[0],q[-1]
        matches=[j for j,(x,y)in enumerate(known+seen)if max(abs(a-x).max(),abs(b-y).max())<tolerance]
        shared=sum(abs(a-x).max()<tolerance or abs(b-y).max()<tolerance for x,y in known)
        if matches:
            duplicates.append(dict(slot=original['slot'],case=original['case'],matching_existing_pair_count=len(matches),reason='Numerically duplicate endpoint pair; excluded without new generation or budget extension'));continue
        seen.append((a,b));world=p.parent/'GEN'/('%02d'%original['slot'])/'scene.world'
        assert sha(source(world))==original['scene_sha256']
        from scene_schema import generated
        generated(world,sha(world),original['obstacles'])
        accepted.append(dict(original,world_file=str(world),status='有路',audited_shared_one_endpoint_existing_pairs=int(shared),audited_duplicate_endpoint_pairs=0))
    evaluation=dict(total=len(accepted),scenes=accepted,excluded_duplicate_endpoint_pairs=duplicates,qualified_manifest_sha256=sha(base/'actual_guard_manifest.json'),pair_tolerance_rad=tolerance,historical_case_references=old_cases,all_generator_and_postprocessing_children_joined=True,additional_generation_or_budget_extension=False,online_evaluated_windows=0,online_skip_reason='P0 maintenance exhausted3 recovery attempts; both F1 versions already fail dev-A/old9 gates',only_for_evaluation_never_tuning=True)
    save(base/'evaluation_manifest.json',evaluation)
    slots=[]
    for row in design['rows']:
        dirs=list((base/'candidates').glob('%02d_*'%row['index']));physical=reviews=passed=0;reasons=collections.Counter()
        for folder in dirs:
            p=folder/'physical_scene.json'
            if p.exists():source(p);physical+=1
            p=folder/'full_guard_review.json'
            if p.exists():v=read(p);reviews+=1;passed+=bool(v['certified'])
            p=folder/'outcome.json'
            if p.exists():reasons[read(p)['reason']]+=1
        slots.append(dict(slot=row['index'],case=row['case'],category=row['category'],seed=row['seed'],candidate_directories=len(dirs),highest_ordinal=max((int(p.name.split('_')[1])for p in dirs),default=None),physical_candidates=physical,full_guard_reviews=reviews,passed_reviews=passed,final_accepted=any(s['slot']==row['index']for s in accepted),outcome_reasons=dict(reasons)))
    summary=dict(status='closed_under_original_budget',raw_accepted=raw['total'],qualified_guard_total=qualified['total'],final_unique_total=len(accepted),categories=dict(collections.Counter(s['category']for s in accepted)),target=8,active_wall_s=raw['active_wall_s'],budget_s=raw['budget_s'],generator_errors=raw['errors'],slots=slots,duplicates_excluded=duplicates,shared_single_endpoint_scenes=sum(s['audited_shared_one_endpoint_existing_pairs']>0 for s in accepted),broader_historical_endpoint_audit=True,scope_note='Frozen generator pre-exclusion used GEN39 plus old9; final audit additionally checks older006/010/014 endpoint references. Any newly identified duplicate is excluded and never replaced after the fixed budget.',no_new_paths_or_trials_started=True,online_evaluated_windows=0,gate='不可判定（不足4个有路困难场景）'if len(accepted)<4 else'未做（P0维护阶段停线，未在线评估）',evaluation_manifest_sha256=sha(base/'evaluation_manifest.json'),inputs=list(inputs.values()))
    save(base/'closed_summary.json',summary);print('DEVB_CLOSED_SUMMARY',len(accepted),'unique scenes; no online evaluation',flush=True)
    return summary
if __name__=='__main__':run()
