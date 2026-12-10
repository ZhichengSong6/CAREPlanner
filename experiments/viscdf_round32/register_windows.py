"""Round31 enrollment: development only; no test cohort can be registered."""
import copy
from runtime_common import *
from round26_common import immutable,R25,FROZEN_AVX
DEV_IDS=[4,6,16,17,19,20,25,26,36,39]
OLD_TASKS={('002','baseline'),('015','nonblocking_box'),('025','baseline'),('022','baseline'),('019','baseline'),('005','detour_box'),('005','nonblocking_box'),('007','nonblocking_box'),('015','detour_box')}
def registration_file(cohort):
    if 'TEST'in cohort.upper():raise RuntimeError('Round31 forbids every test window')
    return OUT/'windows'/('preregistration_'+cohort+'.json')
def row_from(plan,index):
    row=copy.deepcopy(json.loads((R22/'windows/preregistration.json').read_text())['rows'][9]);row.update(plan)
    row.update(index=index,round=32,series='windows',stage='windows',kind='main',stack='F0L',model_payload_audit=False,window_sim_s=60,seed=2026112620)
    row.update(runtime_build_dir=plan.get('runtime_build_dir',str(FROZEN_AVX.parent)),native_record=plan.get('native_record','native_'+plan['report_stack']+'_scope2.json'))
    if plan['report_stack']=='EtP':
        selected=json.loads((OUT/'ETP/active_build.json').read_text());manifest=Path(selected['manifest']);assert sha(manifest)==selected['manifest_sha256']
        row.update(runtime_build_dir=str(Path(json.loads(manifest.read_text())['source_tree']).parent),native_record=manifest.name)
    return row
def scene_plan(scene,mode,group,report_group,rehearsal=False,smoke=False):
    assert scene['split']=='development'and scene['index']in DEV_IDS
    world=Path(scene['world_file']);assert sha(world)==scene['scene_sha256']
    return dict(case=scene['case'],scene='baseline',repeat=1,group=group,report_group=report_group,report_stack=mode,rehearsal=rehearsal,deployment_smoke=smoke,generated_scene_index=scene['index'],generated_world=str(world),generated_world_sha256=sha(world),generated_obstacles=scene['obstacles'],generated_category=scene['category'],generated_version='v1_native50',GEN_C_passed=True,generated_manifest_sha256=sha(OUT/'GEN/final_manifest.json'))
def register(cohort=None):
    cohort=cohort or os.environ.get('CARE_ROUND25_COHORT','CLEAN');path=registration_file(cohort)
    if path.exists():return json.loads(path.read_text())['rows']
    corpus=json.loads((OUT/'GEN/final_manifest.json').read_text());scenes={s['index']:s for s in corpus['scenes']};assert len(scenes)==39 and 15 not in scenes
    if cohort=='SMOKE':
        plans=[]
        for mode,ids,prefix in [('F0L',DEV_IDS,'fl'),('AV-R',[6,19],'ra'),('AV-RG',[6,19],'arg'),('EtP',[6,19],'etp')]:plans.extend(scene_plan(scenes[i],mode,'sm'+prefix+'%02d'%i,'SMOKE',rehearsal='SMOKE',smoke=True)for i in ids)
    elif cohort=='CLEAN':plans=[scene_plan(scenes[4],'F0L','pc','R-CLEAN',rehearsal='R-CLEAN')]
    else:
        approval=OUT/'enrollments'/(cohort+'.json')
        if not approval.exists():raise RuntimeError('Phase not enrolled: '+cohort)
        a=json.loads(approval.read_text());assert a['round']==32 and a['tests_forbidden']and a['model']=='V1'
        plans=a['plans']
        for p in plans:
            if p.get('generated_scene_index')is not None:
                i=p['generated_scene_index']
                if i not in DEV_IDS:
                    devb=json.loads((OUT/'DEVB/final_manifest.json').read_text());assert any(s['index']==i and s['certified']for s in devb['scenes'])
                else:assert p['generated_world_sha256']==scenes[i]['scene_sha256']
            elif(p['case'],p['scene'])not in OLD_TASKS:raise RuntimeError('Not an authorized old-task pairing')
    rows=[row_from(p,i)for i,p in enumerate(plans)];immutable(path,dict(round=32,cohort=cohort,rows=rows,formal_start_limit=185,non_motion_start_limit=30,model='V1',brake_stacks_forbidden=True,test_windows_forbidden=True));return rows
if __name__=='__main__':register()
