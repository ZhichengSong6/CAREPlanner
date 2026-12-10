"""Actual ready-before-arm F1 smoke, reusing the qualified untraced launcher."""
import argparse,subprocess,sys
from common31 import *
HERE=Path(__file__).resolve().parent

def run(index,attempt=1,cohort='F1_SMOKE'):
    from f1_deploy31 import setup,prepare
    setup(cohort)
    if(OUT/'P0/line_stop.json').exists()or(OUT/'contact_stop.json').exists():raise RuntimeError('Deployment/contact stop')
    assert json.loads((OUT/'P0/qualified.json').read_text())['qualified']
    record=prepare(cohort,index,attempt);tag=record['tag'];folder=OUT/'windows'/tag
    from register_windows import register
    variant=register(cohort)[index].get('incremental_variant','F1')
    if(folder/'smoke_started.json').exists():raise RuntimeError('Never reuse a live smoke')
    from disk_accounting import watch,wait_ready
    watch(tag,Path(record['folder']));disk=wait_ready();assert disk['project_upper_bytes']+14e9<=100e9
    from exclusive_compute import allocation
    began=time.time_ns();save(folder/'smoke_started.json',dict(index=index,attempt=attempt,wall_ns=began,counted_start=False,tracing=False,user_stack=variant))
    with allocation('F1 ready-only actual deployment, no arm'):
        child=subprocess.Popen([sys.executable,'-u',str(HERE/'ladder29.py'),'--child',tag],start_new_session=True)
        observer=subprocess.Popen([sys.executable,'-u',str(HERE/'ladder_observe.py'),str(folder),str(child.pid)])
        code=None
        try:code=child.wait(timeout=650)
        finally:
            save(folder/'ladder_child_ended.json',dict(returncode=code,wall_ns=time.time_ns()));observer.wait(timeout=10)
    from launch_evidence import assess
    c=assess(tag,rehearsal=True);inner=Path(record['folder'])/'baseline/fixed/runtime/outputs/cdf_model_ab'/(tag+'_attempt.json')
    subprocess.run([sys.executable,'-u',str(HERE/'review_prearm_stop.py'),tag],check=True)
    independent=json.loads((folder/'prearm_independent_review.json').read_text())
    checks=dict(child_completed=code==0,real_ready_receipt=(folder/'smoke_ready.json').exists(),arm_zero=c['arm_count']==0,motion_zero=c['tracker_original_outputs_total']==0,native_cleanup=inner.exists()and not json.loads(inner.read_text()).get('cleanup',{}).get('remaining',['unknown']),independent_safe=independent['safety_conditions_absent_in_observed_interval'])
    from register_windows import register
    row=register(cohort)[index]
    result=dict(qualified=all(checks.values()),checks=checks,tag=tag,index=index,scene=row['generated_scene_index'],profile_family=row['profile_family'],user_stack=variant,native_manifest_sha256=record['native_manifest_sha256'],began_wall_ns=began,ended_wall_ns=time.time_ns(),counted_start=False,benchmark_arm_count=c['arm_count'],planner_motion_commands=c['tracker_original_outputs_total'])
    save(folder/'smoke_result.json',result);save(OUT/variant/'SMOKE'/(str(index)+'.json'),result)
    if independent['contacts']:save(OUT/'contact_stop.json',dict(tag=tag,contacts=independent['contacts'],wall_ns=time.time_ns()))
    if not result['qualified']:raise RuntimeError('Actual F1 smoke failed '+str(checks))
    print('F1_SMOKE_PASS',index,tag,flush=True);return result

def static(cohort='F1_SMOKE'):
    from f1_deploy31 import setup
    setup(cohort)
    from harness.round25_windows import registered_deployment
    from xml.etree import ElementTree as ET
    _,rows=registered_deployment();results=[]
    variant=rows[0].get('incremental_variant','F1')
    assert all(row.get('incremental_variant','F1')==variant for row in rows)
    for index,row in enumerate(rows):
        proof=json.loads((OUT/variant/'SMOKE'/(str(index)+'.json')).read_text());assert proof['qualified']
        native=json.loads((OUT/'c'/row['native_record']).read_text())
        assert sha(OUT/'c'/row['native_record'])==proof['native_manifest_sha256']
        for rel,h in native['changed_sources'].items():assert sha(Path(native['source_tree'])/rel)==h
        for b in native['binaries'].values():assert sha(b['file'])==b['sha256']
        prepared=json.loads((OUT/'windows'/proof['tag']/'prepared.json').read_text());runtime=Path(prepared['folder'])/'baseline/fixed/runtime'
        assert sha(runtime/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt')=='4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'
        assert(runtime/'devel/setup.bash').is_file()
        for name in('Arm.urdf','Arm_with_self_filter_collision.urdf'):
            urdf=runtime/'src/arm_description/urdf'/name
            for mesh in ET.parse(urdf).findall('.//mesh'):
                uri=mesh.attrib['filename'];assert uri.startswith('package://arm_description/')
                rel='src/arm_description/'+uri[len('package://arm_description/'):]
                assert sha(runtime/rel)==sha(Path(json.loads((OUT/'c/native_F0L_scope2.json').read_text())['source_tree'])/rel)
        assert sha(row['generated_world'])==row['generated_world_sha256'];ET.parse(row['generated_world'])
        checks=json.loads((OUT/'windows'/proof['tag']/'smoke_S6.json').read_text());assert checks['passed']
        results.append(dict(index=index,scene=row['generated_scene_index'],qualified=True,tag=proof['tag']))
    result=dict(qualified=len(results)==16,rows=results,wall_ns=time.time_ns(),native_manifest_sha256=json.loads((OUT/variant/'active_build.json').read_text())['sha256'])
    save(OUT/variant/'deployment_qualified.json',result);print('F1_STATIC16_PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','static']);p.add_argument('--index',type=int,default=0);p.add_argument('--attempt',type=int,default=1);p.add_argument('--cohort',default='F1_SMOKE');a=p.parse_args();run(a.index,a.attempt,a.cohort)if a.action=='run'else static(a.cohort)
