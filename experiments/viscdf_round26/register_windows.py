"""Round26 fixed repetitions and certified GEN development tasks only."""
import copy
from runtime_common import *
from round26_common import immutable,R25,FROZEN_AVX

def registration_file(cohort):
    if cohort not in('REP','GEN','RH','ETP'):raise ValueError('Unknown Round26 cohort')
    return OUT/'windows'/('preregistration_'+cohort+'.json')

def row_from(plan,index):
    template=json.loads((R22/'windows/preregistration.json').read_text())['rows'][9]
    row=copy.deepcopy(template);row.update(plan)
    mode=plan['report_stack']
    row.update(index=index,round=26,series='windows',stage='windows',kind='main',stack='F0L',
        model_payload_audit=False,window_sim_s=60,seed=2026112620,
        runtime_build_dir=str(FROZEN_AVX.parent),native_record='native_'+mode+'_scope2.json')
    return row

def register(cohort=None):
    cohort=cohort or os.environ.get('CARE_ROUND25_COHORT','REP');plans=[]
    if cohort=='ETP'and registration_file(cohort).exists():
        return json.loads(registration_file(cohort).read_text())['rows']
    if cohort=='REP':
        source=OUT/'ORD/repeat_order.json';order=json.loads(source.read_text())
        for p in order['rows']:
            mode=p['mode'];plans.append(dict(case=p['case'],scene=p['scene'],repeat=p['repeat'],
                group={'F0L':'fl','AV-R':'ra','AV-G':'ag','AV-RG':'arg'}[mode],
                report_group='REPEAT',report_stack=mode,rehearsal=False,repeat_order_index=p['index']))
        binding=sha(source)
    elif cohort=='RH':
        plans=[dict(case='010',scene='baseline',repeat=1,group='rf',report_group='R-F0L',
            report_stack='F0L',rehearsal='R-F0L')];binding=sha(OUT/'protocol.json')
    elif cohort=='ETP':
        selection=json.loads((OUT/'ETP/active_build.json').read_text());manifest=Path(selection['manifest'])
        if sha(manifest)!=selection['manifest_sha256']:raise RuntimeError('EtP active build changed')
        plans=[dict(case='010',scene='baseline',repeat=1,group='etp',report_group='R-EtP',report_stack='EtP',rehearsal='R-EtP')]
        binding=sha(OUT/'ETP/preregistration.json')
    else:
        source=OUT/'GEN/final_manifest.json';data=json.loads(source.read_text())
        from verify_gen import loading_matches
        if len(data['scenes'])!=40 or not loading_matches(data,json.loads((OUT/'GEN/loading.json').read_text()),sha(source)):
            raise RuntimeError('Need exact current40 certified and loaded scenes')
        qualification=json.loads((OUT/'qualification/GEN_C.json').read_text())
        if not qualification.get('qualified')or qualification.get('load_only_check_still_required'):
            raise RuntimeError('GEN qualification is incomplete')
        dev=[r for r in data['scenes']if r['split']=='development']
        if len(dev)!=10 or [s['index']for s in dev]!=[4,6,16,17,19,20,25,26,36,39]:
            raise RuntimeError('Fixed development assignment changed')
        for scene in dev+[next(s for s in dev if s['index']==4)]:
            rehearsal=len(plans)==10
            world=Path(scene['world_file'])
            if sha(world)!=scene['scene_sha256']:raise RuntimeError('Frozen scene changed')
            plans.append(dict(case=scene['case'],scene='baseline',repeat=1,
                group='rg'if rehearsal else'g%02d'%scene['index'],report_group='R-GEN'if rehearsal else'GEN-DEV',
                report_stack='F0L',rehearsal='R-GEN'if rehearsal else False,
                generated_scene_index=scene['index'],generated_world=str(world),generated_world_sha256=sha(world),
                generated_obstacles=scene['obstacles'],generated_category=scene['category'],
                generated_version=data['version'],GEN_C_passed=True,generated_manifest_sha256=sha(source)))
        binding=sha(source)
    rows=[row_from(plan,i)for i,plan in enumerate(plans)]
    if cohort=='ETP':
        for row in rows:row.update(runtime_build_dir=str(Path(json.loads(manifest.read_text())['source_tree']).parent),native_record=manifest.name)
    immutable(registration_file(cohort),dict(round=26,cohort=cohort,rows=rows,
        source_binding_sha256=binding,formal_start_limit=92,non_motion_start_limit=10,
        test_task_windows_forbidden=True,brake_stacks_forbidden=True))
    return rows

if __name__=='__main__':register()
