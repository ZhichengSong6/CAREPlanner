"""User Round26 revision A: freeze39 independently of the pending test scene.

This module never generates a scene, changes a search parameter or publishes
motion. The running Round25 generator remains the sole owner of scene15.
"""
from datetime import datetime,timezone
import numpy as np
from round26_common import *

DR=OUT/'DR/revision_A'
BASE=R25/'GEN_versions/v1_native50'
LIVE_TREE=ROOT/'.worktrees/viscdf-tb3-round25'
DEV_IDS=[4,6,16,17,19,20,25,26,36,39]
GENERATOR_FILES=[
 'experiments/viscdf_round25/generate_native50.py',
 'experiments/viscdf_round25/generate_v1_pairing.py',
 'experiments/viscdf_round25/generate_v1.py',
 'experiments/viscdf_round25/generate_v1_proof_skip.py',
 'experiments/viscdf_round25/gen_prior_check.py',
 'experiments/viscdf_round25/gen_voxel_check.py',
 'experiments/viscdf_round25/round25_common.py',
 'experiments/viscdf_round25/run_offline_continuation.py',
 'experiments/viscdf_round24/generate_scenes.py',
 'experiments/viscdf_round24/scene_geometry.cpp',
]

def immutable_bytes(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:raise RuntimeError('Frozen artifact differs: '+str(path))
    else:
        with path.open('xb')as f:f.write(data);f.flush();os.fsync(f.fileno())

def progress():
    paths=list((BASE/'pairings').glob('15_*/GEN/15/generation_progress.json'))
    initial=BASE/'GEN/15/generation_progress.json'
    if initial.exists():paths.append(initial)
    if not paths:raise RuntimeError('No existing scene15 checkpoint; never invent or restart it')
    path=max(paths,key=lambda p:p.stat().st_mtime_ns)
    raw=path.read_bytes();data=json.loads(raw)
    case=(path.relative_to(BASE/'pairings').parts[0].split('case')[-1]
          if BASE/'pairings'in path.parents else json.loads((R24/'GEN/design.json').read_text())['rows'][15]['case'])
    return dict(file=str(path),sha256=hashlib.sha256(raw).hexdigest(),case=case,
        candidate=data['attempt'],candidate_numbering='zero_based',stage=data['stage'],
        planning_begin_wall_ns=data.get('planning_begin_wall_ns'),
        RRT_iteration=None,RRT_iteration_unavailable=True,raw=raw,data=data)

def freeze():
    target=DR/'freeze.json'
    if target.exists():verify_frozen();return json.loads(target.read_text())
    if (OUT/'windows/preregistration_GEN.json').exists():raise RuntimeError('Freeze must precede GEN registration')
    design=json.loads((R24/'GEN/design.json').read_text())
    accepted=[json.loads(p.read_text())for p in sorted((BASE/'accepted/GEN').glob('*/result.json'))]
    ids=[r['index']for r in accepted]
    expected=[i for i in range(40)if i!=15]
    if ids!=expected:raise RuntimeError('Revision A freeze expects the actual39, missing only test scene15: '+str(ids))
    sources=[dict(file=str(LIVE_TREE/rel),sha256=sha(LIVE_TREE/rel))for rel in GENERATOR_FILES]
    native_registration=R25/'GEN/native50_registration.json'
    pairing_registration=R25/'GEN/v1_task_pairing_registration.json'
    native=json.loads(native_registration.read_text());pairing=json.loads(pairing_registration.read_text())
    if sources[0]['sha256']!=native['source_sha256']:raise RuntimeError('Actual live generator differs from its registration')
    if pairing['per_pair_layout_budget']!=300 or pairing['per_path_RRT_budget']!=2500:raise RuntimeError('Original registered budget changed')
    original={r['index']:r for r in design['rows']};assets=[]
    for scene in accepted:
        if any(scene[k]!=original[scene['index']][k]for k in('index','seed','category','split')):raise RuntimeError('Fixed scene design differs')
        if not scene.get('native50_feasible'):raise RuntimeError('Uncertified scene in frozen set')
        result=BASE/'accepted/GEN'/('%02d/result.json'%scene['index'])
        files=[dict(file=str(result),sha256=sha(result))]
        for path_key,hash_key in(('world_file','scene_sha256'),('path_file','path_sha256'),('native50_path_file','native50_path_sha256')):
            path=Path(scene[path_key])
            if sha(path)!=scene[hash_key]:raise RuntimeError('Scene witness differs: '+str(path))
            files.append(dict(file=str(path),sha256=scene[hash_key]))
        assets.append(dict(index=scene['index'],files=files))
    dev=[r for r in accepted if r['split']=='development']
    if[r['index']for r in dev]!=DEV_IDS:raise RuntimeError('Development10 incomplete or reordered')
    now=time.time_ns();stamp=datetime.fromtimestamp(now/1e9,timezone.utc).isoformat()
    snapshot=progress();immutable_bytes(DR/'scene15_progress_at_freeze.json',snapshot['raw'])
    row=original[15];order=[int(row['case'])]+[int(c)for c in np.random.RandomState(row['seed']).permutation(30)if int(c)!=int(row['case'])]
    ordinal=order.index(int(snapshot['case']))
    config=dict(scene_index=15,scene_seed=row['seed'],total_seed=native['seed'],fixed_case_order=order,
        per_pair_layout_budget=300,case_pair_count=30,maximum_layout_slots=9000,
        per_path_RRT_budget=2500,per_edge_refinement_budget=20000,maximum_refinement_depth=24,
        native_voxel_width_m=.05,reference_voxel_width_m=.025,environment_GCDF_margin_m=0.,self_ground_margin_m=.001,
        native_registration=str(native_registration),native_registration_sha256=sha(native_registration),
        pairing_registration=str(pairing_registration),pairing_registration_sha256=sha(pairing_registration),
        original_design_sha256=sha(R24/'GEN/design.json'),generator_sources=sources)
    usage=dict(case=snapshot['case'],case_pair_ordinal_zero_based=ordinal,case_pairs_already_passed=ordinal,
        current_candidate_zero_based=snapshot['candidate'],completed_candidates_in_current_pair=snapshot['candidate'],
        candidate_slots_already_passed_in_fixed_order=ordinal*300+snapshot['candidate'],
        candidate_slots_scope='Search-order positions, including whole pairs rejected at endpoint/reference checks. Not a fabricated count of actual clearance calls or physical trials.',
        actual_cumulative_candidate_evaluations=None,actual_evaluation_count_scope='Historical rejected checkpoints are reused and some pairs fail before layout generation; exact cumulative calls not reconstructed.',
        current_RRT_iteration=None,finest_recorded_stage=snapshot['stage'],checkpoint_sha256=snapshot['sha256'])
    fallback=dict(original_budget_exists=True,additional_24h_budget_applies=False,
        rule='Continue only the existing registered finite30-pair x300-layout /2500-RRT algorithm. No new seed, parameter, task order or restart. On natural budget exhaustion mark15 uncertified and retain the39 certified scenes.',
        corpus_if_exhausted=dict(total=39,development=10,test=29,narrow_channel_certified=9,narrow_channel_requested=10),
        terminology='The original corpus contains development10/test30; missing test scene15 leaves39 total and29 test, never39 test plus10 development.',
        pause_time_accounting='No new wall-time budget. Record all SIGSTOP/SIGCONT intervals; exclude them from any reported active computation duration.')
    immutable(DR/'search_config.json',config);immutable(DR/'budget_and_fallback.json',dict(timestamp_ns=now,timestamp_UTC=stamp,config_sha256=sha(DR/'search_config.json'),used=usage,fallback=fallback))
    dev_rows=[{k:r[k]for k in('index','case','category','split','seed','world_file','scene_sha256','path_file','path_sha256','native50_path_file','native50_path_sha256')}for r in dev]
    immutable(DR/'development10.json',dict(timestamp_ns=now,rows=dev_rows,order=DEV_IDS,all_certified=True))
    manifest=dict(version='v1_native50_revision_A_frozen39',authority='round26_revision_A',total_seed=native['seed'],
        scenes=accepted,development=10,test=29,design_total=40,pending_scene_ids=[15],native_voxel_width_m=.05,
        reference_voxel_width_m=.025,loading_complete=False,test_used_for_online_tuning=False,
        original_design_sha256=sha(R24/'GEN/design.json'),freeze_timestamp_ns=now)
    immutable(OUT/'GEN/final_manifest.json',manifest)
    record=dict(authority='User Round26 revision A,2026-12-08; overrides all earlier execution-order requirements.',
        timestamp_ns=now,timestamp_UTC=stamp,scene_ids=ids,pending_scene_ids=[15],development_ids=DEV_IDS,
        manifest_sha256=sha(OUT/'GEN/final_manifest.json'),development_list_sha256=sha(DR/'development10.json'),
        search_config_sha256=sha(DR/'search_config.json'),budget_and_fallback_sha256=sha(DR/'budget_and_fallback.json'),
        progress_snapshot_sha256=sha(DR/'scene15_progress_at_freeze.json'),generator_sources=sources,scene_assets=assets,
        F0L_manifest_sha256=sha(OUT/'c/native_F0L_scope2.json'),controller_fingerprint=CONTROLLER,
        formal_limit=92,GEN_facility_retries_at_most=2,conditional_formal_maximum=94,nonformal_limit=10,
        no_new_repeats_or_ablations=True,midterm_after_development_host_review_statistics=True,
        waiting_period='Only existing scene15 certification, allowed EtP work within remaining authorized attempts, and P3 provisional package; no new formal window before next user plan.')
    immutable(target,record);verify_frozen();return record

def verify_frozen():
    record=json.loads((DR/'freeze.json').read_text())
    for name,key in(('search_config.json','search_config_sha256'),('budget_and_fallback.json','budget_and_fallback_sha256'),('development10.json','development_list_sha256'),('scene15_progress_at_freeze.json','progress_snapshot_sha256')):
        if sha(DR/name)!=record[key]:raise RuntimeError('Frozen DR changed: '+name)
    if sha(OUT/'GEN/final_manifest.json')!=record['manifest_sha256']:raise RuntimeError('Frozen39 manifest changed')
    if sha(OUT/'c/native_F0L_scope2.json')!=record['F0L_manifest_sha256']:raise RuntimeError('Frozen F0L build changed')
    for row in record['generator_sources']+[f for scene in record['scene_assets']for f in scene['files']]:
        if sha(row['file'])!=row['sha256']:raise RuntimeError('Frozen generator/scene input changed: '+row['file'])
    return record

def manifest_ids(data,manifest_sha256):
    if data.get('authority')!='round26_revision_A':
        if[r['index']for r in data.get('scenes',[])]!=list(range(40)):raise RuntimeError('Original protocol requires40 scenes')
        return list(range(40))
    frozen=verify_frozen()
    if manifest_sha256!=frozen['manifest_sha256']or[r['index']for r in data['scenes']]!=frozen['scene_ids']:
        raise RuntimeError('Revision A requires its exact frozen39, not an arbitrary partial set')
    return frozen['scene_ids']

if __name__=='__main__':
    r=freeze();print(json.dumps(dict(timestamp_UTC=r['timestamp_UTC'],manifest_sha256=r['manifest_sha256'],development_list_sha256=r['development_list_sha256'],search_config_sha256=r['search_config_sha256'],budget_and_fallback_sha256=r['budget_and_fallback_sha256']),ensure_ascii=False),flush=True)
