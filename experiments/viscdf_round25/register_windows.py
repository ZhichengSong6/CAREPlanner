"""Fixed Round25 AV-R and generated development task identities."""
import copy
from runtime_common import *
def registration_file(cohort):
    if cohort not in('AVR','AVR_A','AVG','AVRG','GEN'):raise ValueError('Unknown cohort')
    return OUT/'windows'/('preregistration_'+cohort+'.json')

def register(cohort=None):
    cohort=cohort or os.environ.get('CARE_ROUND25_COHORT','AVR');REG=registration_file(cohort)
    if cohort=='AVR':
        if not REG.exists():raise RuntimeError('Legacy combined ablation registration is closed')
        return json.loads(REG.read_text())['rows']
    manifest=OUT/'GEN/final_manifest.json';data=None
    if cohort=='GEN':
        data=json.loads(manifest.read_text())
        if not data.get('loading_complete')or not all(r.get('loaded')for r in data['scenes']):raise RuntimeError('Finish fixed40 load-only checks before GEN task registration')
        if len(data['scenes'])!=40 or data.get('native_voxel_width_m')!=.05 or not all(r['feasible']and r.get('native50_feasible')and not r['prior_checks']['0.05']['overlap_cells']for r in data['scenes']):raise RuntimeError('Final40 native50 geometry not fixed and qualified')
        from verify_gen import loading_matches
        loading=OUT/'GEN/loading.json';checks=OUT/'GEN/final_checks.json';qualification=OUT/'qualification/GEN_C.json'
        if not all(p.exists()for p in(loading,checks,qualification)):raise RuntimeError('Missing current GEN verification/loading bindings')
        q=json.loads(qualification.read_text())
        if not loading_matches(data,json.loads(loading.read_text()))or not q.get('qualified')or q.get('load_only_check_still_required')or q.get('artifact_check_sha256')!=sha(checks)or q.get('loading_sha256')!=sha(loading)or json.loads(checks.read_text())['manifest_sha256']!=sha(manifest):raise RuntimeError('GEN qualification does not bind the current40 loaded scenes')
    else:
        if not(OUT/'GEN/pre_AVR_freeze.json').exists():raise RuntimeError('Freeze independent GEN design/rules before AV-R; no use of AV-R results for layout construction')
    template=json.loads((R22/'windows/preregistration.json').read_text())['rows'][9]
    av=[('002','baseline'),('015','nonblocking_box'),('025','baseline'),('022','baseline'),('019','baseline'),('005','detour_box'),('005','nonblocking_box'),('007','nonblocking_box'),('015','detour_box')]
    plans=[]
    stack={'AVR_A':'AV-R','AVG':'AV-G','AVRG':'AV-RG'}.get(cohort)
    group={'AVR_A':'ra','AVG':'ag','AVRG':'arg'}.get(cohort)
    if stack is not None:
        for case,scene in av:plans.append(dict(group=group,report_group=stack,report_stack=stack,case=case,scene=scene,rehearsal=False))
    dev=[]if data is None else[r for r in data['scenes']if r['split']=='development']
    if cohort=='GEN'and(len(dev)!=10 or [r['index']for r in dev]!=sorted(r['index']for r in dev)):raise RuntimeError('Development assignment/order changed')
    def generated(scene,rehearsal=False):
        if scene['split']!='development':raise RuntimeError('No test task may start')
        world=Path(scene['world_file'])
        if sha(world)!=scene['scene_sha256']:raise RuntimeError('Final scene changed')
        return dict(group='rg'if rehearsal else'g%02d'%scene['index'],report_group='R-GEN'if rehearsal else'GEN-DEV',report_stack='F0L',
             case=scene['case'],scene='baseline',rehearsal='R-GEN'if rehearsal else False,
             generated_scene_index=scene['index'],generated_world=str(world),generated_world_sha256=sha(world),generated_obstacles=scene['obstacles'],
             generated_category=scene['category'],generated_version=data['version'],GEN_C_passed=True,generated_manifest_sha256=sha(manifest))
    plans.extend(generated(s)for s in dev)
    if stack is not None:plans.append(dict(group='r'+group,report_group='R-'+stack,report_stack=stack,case='010',scene='baseline',rehearsal='R-'+stack))
    else:plans.append(generated(next(s for s in dev if s['index']==4),True))
    rows=[]
    for index,plan in enumerate(plans):
        row=copy.deepcopy(template);row.update(plan)
        row.update(index=index,round=25,series='windows',stage='windows',kind='main',repeat=1,stack='F0L',model_payload_audit=False,
             window_sim_s=60,seed=2026112620,runtime_build_dir=str(TMP/(row['report_stack']+'_deploy')),native_record='native_'+row['report_stack']+'_round25.json')
        rows.append(row)
    value=dict(round=25,cohort=cohort,formal_start_limit=40,non_motion_start_limit=10,rows=rows,GEN_manifest_sha256=None if data is None else sha(manifest),
               independent_GEN_design_freeze_sha256=sha(OUT/'GEN/pre_AVR_freeze.json'),
               brake_branch='No method eligible in20 CV splits; V5 and P3 not registered',test_windows_forbidden=True)
    if REG.exists():
        if json.loads(REG.read_text())!=value:raise RuntimeError('Never change frozen Round25 task identities')
    else:save(REG,value)
    return rows

if __name__=='__main__':register()
