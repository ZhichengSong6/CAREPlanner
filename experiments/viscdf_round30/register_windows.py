"""Round28 fixed smoke, development, rehearsal and preregistered test rows."""
import copy
from runtime_common import *
from round26_common import immutable,R25,FROZEN_AVX

DEV_IDS=[4,6,16,17,19,20,25,26,36,39]

def registration_file(cohort):
    if cohort=='TEST':raise RuntimeError('Round30 never authorizes test windows')
    if cohort not in('SMOKE','GEN'):raise ValueError('Round30 cohort not yet qualified/registered')
    return OUT/'windows'/('preregistration_'+cohort+'.json')

def row_from(plan,index):
    row=copy.deepcopy(json.loads((R22/'windows/preregistration.json').read_text())['rows'][9]);row.update(plan)
    row.update(index=index,round=30,series='windows',stage='windows',kind='main',stack='F0L',
        model_payload_audit=False,window_sim_s=60,seed=2026112620,
        runtime_build_dir=str(FROZEN_AVX.parent),native_record='native_'+plan['report_stack']+'_scope2.json')
    if plan['report_stack']=='EtP':
        selected=json.loads((OUT/'ETP/active_build.json').read_text());manifest=Path(selected['manifest'])
        if sha(manifest)!=selected['manifest_sha256']:raise RuntimeError('EtP active build differs')
        row.update(runtime_build_dir=str(Path(json.loads(manifest.read_text())['source_tree']).parent),native_record=manifest.name)
    return row

def scene_plan(scene,mode,group,report_group,rehearsal=False,smoke=False):
    world=Path(scene['world_file']);assert sha(world)==scene['scene_sha256']
    return dict(case=scene['case'],scene='baseline',repeat=1,group=group,report_group=report_group,
        report_stack=mode,rehearsal=rehearsal,deployment_smoke=smoke,
        generated_scene_index=scene['index'],generated_world=str(world),generated_world_sha256=sha(world),
        generated_obstacles=scene['obstacles'],generated_category=scene['category'],
        generated_version='v1_native50',GEN_C_passed=True,generated_manifest_sha256=sha(OUT/'GEN/final_manifest.json'))

def register(cohort=None):
    cohort=cohort or os.environ.get('CARE_ROUND25_COHORT','GEN');path=registration_file(cohort)
    if path.exists():return json.loads(path.read_text())['rows']
    corpus=json.loads((OUT/'GEN/final_manifest.json').read_text());scenes={s['index']:s for s in corpus['scenes']}
    assert len(scenes)==39 and 15 not in scenes
    dev=[s for s in corpus['scenes']if s['split']=='development'];assert [s['index']for s in dev]==DEV_IDS
    plans=[]
    if cohort=='LADDER':
        plans=[scene_plan(scenes[4],'F0L','l1','SMOKE',rehearsal='LADDER-L1',smoke=True)]
        for level in(2,3,4):
            plans.append(dict(case='010',scene='baseline',repeat=1,group='l'+str(level),report_group='SMOKE'if level==2 else'LADDER',
                report_stack='F0L',rehearsal='LADDER-L'+str(level),deployment_smoke=level==2))
    elif cohort=='SMOKE':
        for mode,ids,prefix in [('F0L',DEV_IDS,'fl'),('AV-R',[6,19],'ra'),('AV-RG',[6,19],'arg'),('EtP',[6,19],'etp')]:
            plans.extend(scene_plan(scenes[i],mode,'sm'+prefix+'%02d'%i,'SMOKE',rehearsal='SMOKE',smoke=True)for i in ids)
    elif cohort=='GEN':
        plans=[scene_plan(scenes[4],'F0L','pc','R-CLEAN',rehearsal='R-CLEAN')]
    elif cohort=='ETP':
        plans=[scene_plan(s,'EtP','eg%02d'%s['index'],'EtP-DEV')for s in dev]
        plans.append(dict(case='010',scene='baseline',repeat=1,group='etp',report_group='R-EtP',report_stack='EtP',rehearsal='R-EtP'))
    elif cohort=='AV':
        plans=[scene_plan(scenes[6],m,prefix,'R-'+m,rehearsal='R-'+m)for m,prefix in[('AV-R','avr'),('AV-RG','avrg')]]
    elif cohort=='TEST':
        contract=json.loads((OUT/'PREREG/status.json').read_text());gate=json.loads((OUT/'GATE/test.json').read_text())
        if not contract.get('qualified')or not gate.get('qualified'):raise RuntimeError('All preregistration and seven test conditions required')
        design=json.loads((OUT/'PREREG/test_order.json').read_text())
        plans=[scene_plan(scenes[r['scene']],r['mode'],'t'+{'F0L':'fl','AV-R':'ra','AV-RG':'arg','EtP':'etp'}[r['mode']]+'%02d'%r['scene'],'TEST')for r in design['rows']]
    rows=[row_from(p,i)for i,p in enumerate(plans)]
    immutable(path,dict(round=30,cohort=cohort,rows=rows,source_binding_sha256=sha(OUT/'GEN/final_manifest.json'),formal_start_limit=70,non_motion_start_limit=25,brake_stacks_forbidden=True,test_windows_forbidden=True))
    return rows

if __name__=='__main__':register()
