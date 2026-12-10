"""Run actual gates on isolated retained fixtures before freezing gate source."""
import argparse,subprocess,sys,shutil
from common31 import *
GATES=['paths32.json','paths_config31.py','common31.py','common30.py','round26_common.py','audit31.py','gate31.py','register_windows.py','static29.py','start29.py','host_control.py','host_monitor.py','readiness_pipe.py','check_readiness_pipe.py','freshness29.py','harness/round25_windows.py','harness/round22_prearm.py','run_task29.py','smoke29.py','p0_driver31.py','validate32.py','aux31.py']
GATES += ['f1_deploy31.py','f1_smoke31.py','f1_task31.py','f2_deploy32.py','infrastructure_check31.py']

def paper36():
    # Compatibility entry/file name; evidence contains58, not36.
    p=OUT/'DK/paper_rechecks/after/completed.json'
    proof=json.loads(p.read_text());assert proof['qualified'] and proof['original58_recomputed_equal']==58
    original=STUDY/'viscdf_round31/PKG/v4/manifest.json'
    assert sha(original)==proof['parent_manifest_sha256']
    manifest=json.loads(original.read_text());assert len(manifest['inputs'])==5944 and len(manifest['outputs'])==58
    for row in manifest['inputs']+manifest['outputs']:
        assert sha(row['file'])==row['sha256'],row['file']
    value=dict(qualified=True,wall_ns=time.time_ns(),input_count=5944,output_count=58,
        manifest_sha256=sha(original),all_SHA_equal=True,independent_numeric_replay=str(p),
        independent_numeric_replay_sha256=sha(p),compatibility_filename='paper36.json')
    save(OUT/'AUX/paper36.json',value);print('HISTORICAL58_SHA_PASS',flush=True);return value
def fixture():
    for name in ('test_escape_binding32.py','test_f2_deployment32.py','test_f2_timing32.py','test_f2_components32.py'):
        subprocess.run([sys.executable,str(Path(__file__).with_name(name))],cwd=os.getcwd(),check=True)
    scratch();from audit31 import run as audit
    audit()
    from dedup31 import test as dedup_test
    dedup_test()
    from gate31 import conditions
    flags=dict(rehearsal='R-CLEAN',p0=False,smokes=True,static=True,paper=True,auxiliary=True,contact=False,line_stop=False,pending=0,formal=0,nonformal=0,disk_good=True,bytes_used=70e9,test=False)
    assert conditions(**flags)==[]
    for field,value,expected in [('contact',True,'contact stop'),('line_stop',True,'deployment line stopped'),('test',True,'test windows forbidden'),('bytes_used',87e9,'14GB reserve unavailable'),('formal',185,'quota exhausted'),('auxiliary',False,'auxiliary offline regressions/freeze missing')]:
        assert expected in conditions(**dict(flags,**{field:value}))
    assert 'P0 qualification missing'in conditions(**dict(flags,rehearsal=False))
    import register_windows as registration,static29
    f=TMP/'gate_fixtures'/str(time.time_ns());f.mkdir(parents=True)
    for name in('c','controller','build','GEN','ETP'):
        for p in(OUT/name).glob('*.json'):
            q=f/name/p.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    for p in(R29/'SMOKE/qualified').glob('*.json'):
        r=json.loads(p.read_text());q=f/'SMOKE/qualified'/p.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
        old=R29/'windows'/r['tag']/'prepared.json';new=f/'windows'/r['tag']/'prepared.json';new.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old,new)
    live_static=OUT/'PREFLT/latest_static.json';before_static=sha(live_static)if live_static.exists()else None
    old_static,old_registration=static29.OUT,registration.OUT
    try:
        static29.OUT=f;registration.OUT=f
        # Actual retained qualified private runtimes, no simulated live result.
        actual=static29.run();assert actual['qualified']and len(actual['rows'])==16
    finally:static29.OUT=old_static;registration.OUT=old_registration
    assert(sha(live_static)if live_static.exists()else None)==before_static,'Fixture must not alter live qualification'
    from check_supervisor_clock import run as clock_test
    clock_test()
    from check_readiness_pipe import run as readiness_test
    readiness_test()
    from controller_binding import expected,digest
    assert digest(expected())=='eb5c9ab81f15e46b4464e00e53ab278527ca4ac928937d2fb01bf8ba11df6edd'
    paper36()
    result=dict(qualified=True,wall_ns=time.time_ns(),cwd=os.getcwd(),fixture=str(f),actual_static16_on_retained_runtimes=True,no_live_qualification_generated=True,gate_negative_cases_passed=True,no_simulation_or_arm=True)
    save(OUT/'AUX/fixture_runs'/('run_'+str(result['wall_ns'])+'.json'),result);print('AUX_FIXTURE_PASS',os.getcwd(),flush=True)
def freeze():
    rows=[json.loads(p.read_text())for p in(OUT/'AUX/fixture_runs').glob('*.json')]
    if not{str(ROOT),str(WORKTREE)}.issubset({r['cwd']for r in rows if r['qualified']}):raise RuntimeError('Both cwd fixtures must complete')
    from paths_config31 import HERE
    files=[dict(file=str(HERE/p),sha256=sha(HERE/p))for p in GATES]
    save(OUT/'AUX/frozen_gates.json',dict(wall_ns=time.time_ns(),files=files,fixture_runs=rows));save(OUT/'AUX/qualified.json',dict(qualified=True,wall_ns=time.time_ns(),freeze_sha256=sha(OUT/'AUX/frozen_gates.json')));print('AUX_FROZEN',len(files),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['fixture','freeze','paper']);a=p.parse_args();{'fixture':fixture,'freeze':freeze,'paper':paper36}[a.action]()
