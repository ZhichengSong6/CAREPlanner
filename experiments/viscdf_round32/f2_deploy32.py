"""Incremental build registration and inherited deployment; no new launch gate."""
import argparse,copy,sys
from common31 import *
HERE=Path(__file__).resolve().parent
VARIANTS=('F2_1','F2_1r1','F2_3','F2_4','F2_5')
FLAGS=['CARE_F2_INITIAL_ESCAPE','CARE_F2_DECISION_AUDIT']
OFF=['CARE_F1_OCCUPIED_CANDIDATES','CARE_F1_OBSTACLE_OBSERVATION','CARE_F1_EXHAUSTION_RECOVERY','CARE_F1_DECISION_AUDIT','CARE_OCCUPIED_VOLUME_QP_ENABLED']

def flags_for(variant):
    if variant in ('F2_1','F2_1r1'):
        return FLAGS,OFF
    # Failed escape and unqualified cube are disabled, independently of the
    # retained passive recorders. No old multi-component F1 policy is enabled.
    decision_flags={
        'F2_3':['CARE_F1_OBSTACLE_OBSERVATION'],
        'F2_4':['CARE_F1_EXHAUSTION_RECOVERY'],
    }
    if variant not in decision_flags:
        raise ValueError('No component policy approved and frozen for '+variant)
    enabled=['CARE_F2_DECISION_AUDIT','CARE_F1_DECISION_AUDIT',*decision_flags[variant]]
    return enabled,[key for key in OFF+['CARE_F2_INITIAL_ESCAPE'] if key not in enabled]

def variant_of(cohort):
    result=next((v for v in VARIANTS if cohort.startswith(v+'_')),None)
    if not result:raise ValueError(cohort)
    return result

def manifest(variant):
    from f2_build32 import configure
    b=configure(variant);root,out,tree=b.overlay(variant)
    original=OUT/'c/native_F0L_scope2.json';m=json.loads(original.read_text());m['source_tree']=str(tree)
    for rel in m['changed_sources']:m['changed_sources'][rel]=sha(tree/rel)
    for p in (HERE/'F2_source'/variant).rglob('*'):
        if p.is_file()and'__pycache__'not in p.parts:m['changed_sources'][p.relative_to(HERE/'F2_source'/variant).as_posix()]=sha(p)
    planner=json.loads((out/'compiled.json').read_text());selector=json.loads((out/'compiled_selector.json').read_text())
    replacements={'local_sparse_scp_planner_node':planner,'trajectory_vbc_selector_temporal_cluster_node':selector}
    for record in m['binaries'].values():
        p=replacements.get(Path(record['file']).name)
        if p:record.update(file=p['binary'],sha256=p['sha256'])
    active,disabled=flags_for(variant)
    interventions={
        'F2_1':'initial_point_escape_only_plus_logging',
        'F2_1r1':'initial_point_escape_only_plus_logging',
        'F2_3':'known_obstacle_observation_only_plus_passive_logging',
        'F2_4':'bounded_exhaustion_recovery_only_plus_passive_logging',
    }
    m.update(round32_variant=variant,incremental_flags=active,incremental_parent_sha256=sha(original),
             intervention=interventions[variant],model='V1')
    if variant not in ('F2_1','F2_1r1'):m['incremental_disabled_flags']=disabled
    target=OUT/'c'/('native_'+variant+'_scope2.json')
    if target.exists():assert json.loads(target.read_text())==m,'A registered scientific build is immutable'
    else:save(target,m)
    save(out/'active_build.json',dict(manifest=str(target),sha256=sha(target)))
    return target

def enrollment(variant):
    from register_windows import register,scene_plan,DEV_IDS
    scenes={s['index']:s for s in json.loads((OUT/'GEN/final_manifest.json').read_text())['scenes']}
    configs=[]
    short=variant.replace('F2_','f2')
    for mode,ids,label in [('F0L',DEV_IDS,'fl'),('AV-R',[6,19],'ra'),('AV-RG',[6,19],'rg'),('EtP',[6,19],'et')]:
        for i in ids:
            p=scene_plan(scenes[i],'F0L',short+'s'+label+f'{i:02d}','SMOKE',rehearsal='SMOKE',smoke=True)
            p['profile_family']=mode;configs.append(p)
    rehearsal=scene_plan(scenes[4],'F0L','r'+short,'R-'+variant,rehearsal='R-'+variant)
    rehearsal['planning_file_trace']=True
    tasks=[]
    for i in DEV_IDS:
        p=scene_plan(scenes[i],'F0L',short+'g'+f'{i:02d}',variant+'_DEV');p['planning_file_trace']=i in(4,6);tasks.append(p)
    for case,scene in [('002','baseline'),('015','nonblocking_box'),('025','baseline'),('022','baseline'),('019','baseline'),('005','detour_box'),('005','nonblocking_box'),('007','nonblocking_box'),('015','detour_box')]:
        tasks.append(dict(case=case,scene=scene,repeat=1,group=short+'old'+case+('n'if scene=='nonblocking_box'else'd'if scene=='detour_box'else'e'),report_group=variant+'_OLD',report_stack='F0L',rehearsal=False))
    for suffix,rows in [('SMOKE',configs),('REHEARSAL',[rehearsal]),('DEV',tasks)]:
        cohort=variant+'_'+suffix
        for p in rows:p.update(native_record='native_'+variant+'_scope2.json',runtime_build_dir=str(TMP/variant),user_stack=variant,incremental_variant=variant,f1_features=True)
        payload=dict(round=32,tests_forbidden=True,model='V1',plans=rows);path=OUT/'enrollments'/(cohort+'.json')
        if path.exists():assert json.loads(path.read_text())==payload
        else:save(path,payload)
        register(cohort)
    print('F2_ENROLLED',variant,len(configs),len(tasks),flush=True)

def setup(cohort):
    variant=variant_of(cohort)
    os.environ.update(CARE_ROUND25_COHORT=cohort,CARE_FILE_OPEN_AUDIT='false')
    reference=json.loads((OUT/'windows'/json.loads((OUT/'P0/qualified.json').read_text())['rehearsal']/'prepared.json').read_text())['environment']
    for key in ('DISPLAY','XAUTHORITY','CARE_RENDERER'):
        if key in reference:os.environ[key]=reference[key]
    sys.path[:0]=[str(HERE/'harness'),str(HERE),str(WORKTREE/'experiments/viscdf_round22/harness')]
    import round22_runtime
    if getattr(round22_runtime,'_f2_hook_installed',False):
        assert round22_runtime._f2_hook_variant==variant;return
    round22_runtime._f2_hook_installed=True;round22_runtime._f2_hook_variant=variant
    previous=round22_runtime.install
    def install(root,runtime,row,controls):
        previous(root,runtime,row,controls)
        assert row.get('incremental_variant')==variant and row['native_record']=='native_'+variant+'_scope2.json'
        active,disabled=flags_for(variant)
        env=controls['environment'];env.update({k:'false'for k in disabled});env.update({k:'true'for k in active})
        folder=OUT/'windows'/Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']).name
        (folder/'f2_escape_audit').mkdir(parents=True,exist_ok=True)
        env['CARE_F2_ESCAPE_EVIDENCE_FILE']=str(folder/'f2_escape_audit/native')
        save(folder/'effective_controls.json',env)
    round22_runtime.install=install

def prepare(cohort,index,attempt):
    variant=variant_of(cohort)
    setup(cohort)
    from register_windows import register
    from harness.round25_windows import prepare as make
    from run_round11_b import tag_for
    from readiness_pipe import install
    row=register(cohort)[index];install(OUT/'windows'/tag_for(row,attempt))
    result=make(index,attempt)
    env=json.loads((Path(result['folder'])/'registered_effective_controls.json').read_text())['environment']
    active,disabled=flags_for(variant)
    assert all(env.get(k)=='true'for k in active) and all(env.get(k)=='false'for k in disabled)
    assert env['CARE_AV_RANDOM_VIEW']=='false'and env['CARE_AV_GEOMETRIC_GUIDANCE']=='false'
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['manifest','enroll']);p.add_argument('--variant',default='F2_1');a=p.parse_args();manifest(a.variant)if a.action=='manifest'else enrollment(a.variant)
