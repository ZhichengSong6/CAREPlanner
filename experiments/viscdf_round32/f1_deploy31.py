"""Separately enrolled F1 deployments; never edits frozen actors or P0 receipts."""
import argparse,copy,sys
from common31 import *
HERE=Path(__file__).resolve().parent
FLAGS=['CARE_F1_OCCUPIED_CANDIDATES','CARE_F1_OBSTACLE_OBSERVATION','CARE_F1_EXHAUSTION_RECOVERY','CARE_F1_DECISION_AUDIT']
def manifest():
    from f1_build31 import overlay
    root,out,tree=overlay('F1');compiled=json.loads((out/'compiled.json').read_text())
    for p in (out/'checks/native_metric.json',):assert json.loads(p.read_text())['qualified']
    policies=[json.loads(p.read_text())for p in(out/'checks').glob('policy_*.json')]
    assert {str(ROOT),str(WORKTREE)}.issubset({p['cwd']for p in policies if p['qualified']})
    m=json.loads((OUT/'c/native_F0L_scope2.json').read_text());m['source_tree']=str(tree)
    for rel in list(m['changed_sources']):m['changed_sources'][rel]=sha(tree/rel)
    for p in (HERE/'F1_source').rglob('*'):
        if p.is_file()and'__pycache__'not in p.parts:m['changed_sources'][p.relative_to(HERE/'F1_source').as_posix()]=sha(p)
    found=[]
    for name,b in m['binaries'].items():
        if Path(b['file']).name=='local_sparse_scp_planner_node':
            b.update(file=compiled['binary'],sha256=compiled['sha256']);found.append(name)
    assert len(found)==1
    m.update(round31_variant='F1',F1_model='V1',F1_flags=FLAGS,F1_parent_manifest_sha256=sha(OUT/'c/native_F0L_scope2.json'))
    target=OUT/'c/native_F1_scope2.json'
    if target.exists():assert json.loads(target.read_text())==m,'Never mutate a frozen F1 build'
    else:save(target,m)
    save(out/'scientific_identity.json',dict(native_manifest_sha256=sha(target),model_sha256='4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002',planner_binary_sha256=compiled['sha256'],flags=FLAGS,parent_frozen_build_unchanged=True))
    return target

def enrollment():
    from register_windows import register,scene_plan,DEV_IDS
    scenes={s['index']:s for s in json.loads((OUT/'GEN/final_manifest.json').read_text())['scenes']}
    configs=[]
    for mode,ids,prefix in [('F0L',DEV_IDS,'f1sm'),('AV-R',[6,19],'f1sr'),('AV-RG',[6,19],'f1srg'),('EtP',[6,19],'f1se')]:
        # At this stage all16 smoke configurations use the F1 baseline policy.
        # Control replacements will receive their own enrolled builds only P7.
        for i in ids:
            p=scene_plan(scenes[i],'F0L',prefix+'%02d'%i,'F1_SMOKE',rehearsal='SMOKE',smoke=True)
            p.update(native_record='native_F1_scope2.json',runtime_build_dir=str(TMP/'F1'),user_stack='F1',f1_features=True,profile_family=mode)
            configs.append(p)
    # These are F1 checks on the same16 scene/profile slots, not control qualifications.
    cohorts={'F1_SMOKE':configs,'F1_REHEARSAL':[scene_plan(scenes[4],'F0L','rf1','R-F1',rehearsal='R-F1')]}
    plans=[]
    for i in DEV_IDS:
        p=scene_plan(scenes[i],'F0L','f1g%02d'%i,'F1_DEV');p['planning_file_trace']=i in(4,6);plans.append(p)
    for case,scene in [('002','baseline'),('015','nonblocking_box'),('025','baseline'),('022','baseline'),('019','baseline'),('005','detour_box'),('005','nonblocking_box'),('007','nonblocking_box'),('015','detour_box')]:
        plans.append(dict(case=case,scene=scene,repeat=1,group='f1old'+case+('n'if scene=='nonblocking_box'else'd'if scene=='detour_box'else''),report_group='F1_OLD',report_stack='F0L',rehearsal=False))
    cohorts['F1_DEV']=plans
    for cohort,rows in cohorts.items():
        for p in rows:p.update(native_record='native_F1_scope2.json',runtime_build_dir=str(TMP/'F1'),user_stack='F1',f1_features=True)
        if cohort=='F1_REHEARSAL':rows[0]['planning_file_trace']=True
        payload=dict(round=31,tests_forbidden=True,model='V1',plans=rows);p=OUT/'enrollments'/(cohort+'.json')
        if p.exists():assert json.loads(p.read_text())==payload
        else:save(p,payload)
        register(cohort)
    print('F1_ENROLLED',len(configs),'smokes',len(plans),'formal',flush=True)

def setup(cohort):
    if cohort.startswith('F2_'):
        from f2_deploy32 import setup as incremental_setup
        return incremental_setup(cohort)
    assert cohort.startswith('F1_');os.environ.update(CARE_ROUND25_COHORT=cohort,CARE_FILE_OPEN_AUDIT='false')
    reference=json.loads((OUT/'windows'/json.loads((OUT/'P0/qualified.json').read_text())['rehearsal']/'prepared.json').read_text())['environment']
    for key in ('DISPLAY','XAUTHORITY','CARE_RENDERER'):
        if key in reference:os.environ[key]=reference[key]
    sys.path[:0]=[str(HERE/'harness'),str(HERE),str(WORKTREE/'experiments/viscdf_round22/harness')]
    import round22_runtime
    if getattr(round22_runtime,'_f1_hook_installed',False):return
    round22_runtime._f1_hook_installed=True
    previous=round22_runtime.install
    def install(root,runtime,row,controls):
        previous(root,runtime,row,controls)
        assert row.get('f1_features')and row['native_record']in('native_F1_scope2.json','native_F1_pyfix_scope2.json','native_F1prime_scope2.json')
        env=controls['environment'];env.update({flag:'true'for flag in FLAGS})
        # Flags are bound before the enclosing immutable effective-controls file.
        folder=OUT/'windows'/Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']).name
        save(folder/'effective_controls.json',env)
    round22_runtime.install=install
    previous_goal=round22_runtime.install_goal_observer
    def goal_observer(runtime,row):
        changes=previous_goal(runtime,row)
        if row.get('f1_features')and row.get('deployment_smoke')is True:
            assert row['report_group']=='F1_SMOKE'and row['user_stack']=='F1'
            from round11_runtime import put
            relative=Path('scripts/wait_for_phase_d_goal.py');p=runtime/relative
            text=p.read_text();anchor='from smoke_mode import finish'
            assert text.count(anchor)==1
            put(runtime,relative,text.replace(anchor,'from f1_smoke_mode31 import finish').encode(),p.stat().st_mode)
        return changes
    round22_runtime.install_goal_observer=goal_observer

def prepare(cohort,index,attempt):
    if cohort.startswith('F2_'):
        from f2_deploy32 import prepare as incremental_prepare
        return incremental_prepare(cohort,index,attempt)
    setup(cohort)
    from register_windows import register
    from harness.round25_windows import prepare as make
    from run_round11_b import tag_for
    from readiness_pipe import install
    row=register(cohort)[index];tag=tag_for(row,attempt);install(OUT/'windows'/tag)
    result=make(index,attempt)
    controls=json.loads((Path(result['folder'])/'registered_effective_controls.json').read_text())['environment']
    assert all(controls.get(flag)=='true'for flag in FLAGS)
    assert controls['CARE_AV_RANDOM_VIEW']=='false'and controls['CARE_AV_GEOMETRIC_GUIDANCE']=='false'
    print('F1_PREPARED',tag,flush=True);return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['manifest','enroll','prepare']);p.add_argument('--cohort',default='F1_REHEARSAL');p.add_argument('--index',type=int,default=0);p.add_argument('--attempt',type=int,default=1);a=p.parse_args()
    manifest()if a.action=='manifest'else enrollment()if a.action=='enroll'else prepare(a.cohort,a.index,a.attempt)
