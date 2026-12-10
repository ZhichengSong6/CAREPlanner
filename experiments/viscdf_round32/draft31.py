"""Round31 test amendment draft only; no authorization or test launch."""
from common31 import *
def run():
    snapshot=OUT/'P9/resource_snapshot.json'
    monitor=snapshot if snapshot.exists()else STUDY/'viscdf_round23/disk_v2/live.json'
    disk=json.loads(monitor.read_text());used=disk['project_upper_bytes']
    facts=json.loads((OUT/'P6/formal_facts.json').read_text());storage=json.loads((OUT/'P9/storage_snapshot.json').read_text())
    packet_mean=facts['packet_mean_core_bytes']+facts['packet_mean_actual_audit_bytes']
    mirror_mean=storage['mean_additional_private_and_metadata_allocated_bytes'];mean=packet_mean+mirror_mean
    original=[dict(file=str(R28/'PREREG/test_order.json'),sha256='14891501332182c1d1d2f5fa1a69a25417da64d3cd0c6369cc7c3188d470cbaf'),dict(file=str(R28/'PREREG/analysis_contract.json'),sha256='e5c57129108b25af247f85d66d4ae2982bcbfb1bc8edfdc22c352911bf9083a4')]
    for r in original:assert sha(r['file'])==r['sha256']
    p=OUT/'P1/search/actual_guard_test_counts.json';geometry=json.loads(p.read_text())if p.exists()else None
    schemes=[]
    for name,stacks in [('A',['F1','AV-R1','AV-RG1','EtP1']),('B',['F1','AV-R1','AV-RG1','EtP1','AV-O3'])]:
        n=29*len(stacks);persistent=used+n*mean;peak=persistent+8_000_000_000
        capped=used+n*(100_000_000+mirror_mean)+8_000_000_000
        schemes.append(dict(
            name=name,stacks=stacks,nominal_scenes=29,nominal_windows=n,
            measured_mean_core_plus_actual_audit_bytes=packet_mean,
            measured_mean_additional_private_and_metadata_bytes=mirror_mean,
            current_allocated_bytes=used,projected_persistent_end_bytes=persistent,
            projected_peak_with4GB_temporary_and4GB_failure_reserve_bytes=peak,
            budget_with_additional10GB_free_cushion_bytes=peak+10_000_000_000,
            budget_fits100GB=peak+10_000_000_000<=100_000_000_000,
            conservative_packet_caps_plus_retained_mirrors_peak_bytes=capped,
            conservative_budget_with10GB_cushion_bytes=capped+10_000_000_000,
            scope='Round31 closed-window core/audit sizes plus retained runtime mirrors and metadata.4GB temporary+4GB failure retention are peak reserves;10GB free cushion is budget headroom. Unbuilt controls may differ; refresh before an approved test.'))
    evaluated={k:dict(manifest_sha256=v['native_manifest_sha256'],development_passed=v['overall_passed'])for k,v in facts['acceptances'].items()}
    value=dict(version='round31_draft_only',effective=False,user_approval_required=True,wall_ns=disk['wall_ns'],resource_snapshot=str(monitor),resource_snapshot_is_final=snapshot.exists(),storage_snapshot_sha256=sha(OUT/'P9/storage_snapshot.json'),VisCDF=dict(name='V1',sha256='4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002',V25_cancelled_by_user=True,change_after_test_start_forbidden=True),baseline='No qualifying planner this round: both allowed versions failed; neither draft authorizes testing',evaluated_builds=evaluated,control_builds_status='Not built: P7 skipped under failed P6 gates',schemes=schemes,primary='F1 simulation time / AV-R1 simulation time; paired CI and two-sided Wilcoxonp<0.05 separately, outside secondary Holm family. Faster requires ratio<1, CI excluding1 andp<0.05.',secondary='F1 vs EtP1 and F1 vs AV-RG1; schemeB adds F1 vs AV-O3. Holm correction within this secondary family.',statistics='Scene paired geometric mean time ratios, scene bootstrap10000, Wilson reach CI, exact paired McNemar, window clustered3s seen-rate bootstrap.',scene_policy='Only provably illegal start or goal may be excluded after user approval. Full-guard search unresolved is not grounds for exclusion. Main analysis uses all remaining scenes, with 有路/未定 strata supplemental.',test_geometry_category_counts=None if geometry is None else geometry['counts'],test_detail_seal_sha256=None if geometry is None else geometry['sealed_sha256'],window_sim_s=60,failures_time_s=60,wall_time_separate=True,EtP_supplement='Elapsed simulation time minus measured decision waiting is an optimistic supplementary analysis only, not an actual completed run.',model_and_builds_frozen_before_tests=True,original_protocols_unchanged=original,no_tests_this_round=True,pending=['A new user-approved development step: both evaluated planner versions fail','Counterpart stack audit/certification and EtP1 credibility','User approval of amendmentA/B','New paired order and selected build/model freeze after approval','Disk reserve recovery; retained deployment mirrors included in this forecast'],source_sha256=sha(__file__))
    target=OUT/'P9/test_amendment_draft.json';save(target,value);save(OUT/'P9/test_amendment_SHA.json',dict(file=str(target),sha256=sha(target),effective=False,wall_ns=time.time_ns()));print('ROUND31_DRAFT_SHA',sha(target),flush=True)
if __name__=='__main__':run()
