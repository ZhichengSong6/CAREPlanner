"""Join the owned existing generator, then qualify retained witnesses only.

No generation, changed seed, extended budget, planner or simulator is started.
The process group is registered so every future live allocation can pause it.
"""
import subprocess,sys
from common31 import *
HERE=Path(__file__).resolve().parent

def run():
    from host_control import process,monitor_identity
    monitor_identity();original=json.loads((OUT/'HOST/P0_manual_pause.json').read_text())
    coordinator=next(r for r in original['leaders']if 'devb31.py run'in r['cmdline'])
    me=process(os.getpid());save(OUT/'HOST/offline_jobs/devb_postprocessing.json',me)
    source=HERE/'full_guard_qualification31.py';registered=sha(source)
    save(OUT/'DEVB/postprocessing.json',dict(status='waiting_for_existing_generator',pid=os.getpid(),source_sha256=sha(__file__),qualification_source_sha256=registered,no_new_searches=True,wall_ns=time.time_ns()))
    while True:
        current=process(coordinator['pid'])
        if current is None or current['state']=='Z':break
        if any(current[k]!=coordinator[k]for k in('start_ticks','pgid','cmdline')):raise RuntimeError('Generator PID identity changed; do not touch it')
        time.sleep(2)
    final=OUT/'DEVB/final_manifest.json';value=json.loads(final.read_text());assert value['all_children_joined']
    assert sha(source)==registered,'Qualifier changed while waiting; explicit review required'
    env=dict(os.environ,PYTHONPATH=':'.join([str(HERE),str(WORKTREE/'experiments/viscdf_round24'),str(WORKTREE/'experiments/viscdf_round23')]),MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',LD_LIBRARY_PATH=str(ROOT/'devel/lib')+':/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu',TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP))
    code='from full_guard_qualification31 import qualify_devb;qualify_devb()'
    subprocess.run(['/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python','-u','-c',code],cwd=WORKTREE,env=env,check=True)
    qualified=OUT/'DEVB/actual_guard_manifest.json';q=json.loads(qualified.read_text());assert q['all_children_joined']
    save(OUT/'DEVB/postprocessing.json',dict(status='complete',all_generator_children_joined=True,raw_manifest_sha256=sha(final),qualified_manifest_sha256=sha(qualified),raw_total=value['total'],qualified_total=q['total'],active_wall_s=value['active_wall_s'],no_new_searches=True,no_model_or_coefficient_changes=True,wall_ns=time.time_ns()))
    print('DEVB_POSTPROCESSING_COMPLETE',q['total'],'qualified scenes; all generator children joined',flush=True)
if __name__=='__main__':run()
