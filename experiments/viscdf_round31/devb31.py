"""Unchanged v1/native50 generator, new seeds/pairs, extra full-guard acceptance.

Geometry-only dev-B is reserved for evaluation. It cannot tune F1 or P1.
"""
import argparse,concurrent.futures,signal,subprocess,sys
import numpy as np
from common31 import *
HERE=Path(__file__).resolve().parent
BASE=OUT/'DEVB';DESIGN=BASE/'design.json'
TASKS=ROOT/'experiments/phase_e_static_baseline_20261030/template/fixed/runtime_inputs/phase_e_goal_sampling/phase_e_obstacle_goal_pool_30.json'
def register():
    tasks=json.loads(TASKS.read_text())['cases'];scenes=json.loads((R29/'GEN/final_manifest.json').read_text())['scenes'];pairs=[]
    for s in scenes:
        with np.load(s['native50_path_file'])as z:pairs.append((z['q0'].copy(),z['qgoal'].copy()))
    for i in[2,5,7,15,19,22,25]:pairs.append((np.asarray(tasks[i]['initial_q']),np.asarray(tasks[i]['terminal_best_q'])))
    available=[]
    for i,t in enumerate(tasks):
        q0=np.asarray(t['initial_q']);qg=np.asarray(t['terminal_best_q'])
        if not any(max(abs(q0-a).max(),abs(qg-b).max())<1e-10 for a,b in pairs):available.append(i)
    rng=np.random.RandomState(202612093108%2**32);order=rng.permutation(available);assert len(order)>=8
    rows=[]
    for slot,i in enumerate(order[:8]):
        t=tasks[int(i)];q0=np.asarray(t['initial_q']);qg=np.asarray(t['terminal_best_q']);shared=sum((abs(q0-a).max()<1e-10)or(abs(qg-b).max()<1e-10)for a,b in pairs)
        rows.append(dict(index=slot,case='%03d'%i,category='detour'if slot%2==0 else'narrow_channel',split='development',seed=int(rng.randint(0,2**31-1)),shared_single_endpoint_existing_pairs=int(shared)))
    files=['generate_scenes.py','scene_geometry.cpp'];sources=[WORKTREE/'experiments/viscdf_round24'/p for p in files]+[WORKTREE/'experiments/viscdf_round25'/p for p in ['generate_native50.py','generate_v1.py','generate_v1_pairing.py','generate_v1_equivalent.py','generate_v1_proof_skip.py','gen_prior_check.py','gen_voxel_check.py']]
    estimate=dict(target=8,detour=4,narrow=4,workers=4,active_wall_budget_s=43200,historical_note='Original native50 corpus required many rejected layouts and case pairings; eight newly unique pairs may exhaust the12h cap. Produce only complete guard-certified scenes; no guaranteed yield.',original_generator_per_seed_layout_budget=300,original_rrt_iterations=2500,full_guard_extra_certificate_active_s_per_candidate=900,case_pair_comparison_tolerance_rad=1e-10,shared_one_endpoint_allowed=True,case_replacement_forbidden=True,new_seed_order='base slot seed +104729*candidate ordinal modulo2^31-1, fixed before any generation')
    value=dict(wall_ns=time.time_ns(),total_seed=202612093108,rows=rows,task_sha256=sha(TASKS),generator_sources=[dict(file=str(p),sha256=sha(p))for p in sources],estimate=estimate,no_online_results_used=True,evaluation_only=True)
    if DESIGN.exists():raise RuntimeError('Do not replace frozen dev-B design')
    save(DESIGN,value);save(OUT/'DR/devB_budget_estimate.json',dict(wall_ns=time.time_ns(),design_sha256=sha(DESIGN),**estimate));print('DEVB_REGISTERED',sha(DESIGN),flush=True)
def generate(slot,ordinal):
    scratch();sys.path.insert(1,str(WORKTREE/'experiments/viscdf_round25'))
    import generate_native50 as native,generate_v1 as initial,generate_v1_pairing as pairing
    design=json.loads(DESIGN.read_text());row=dict(design['rows'][slot]);row['seed']=int((row['seed']+104729*ordinal)%(2**31-1))
    for r in design['generator_sources']:assert sha(r['file'])==r['sha256']
    candidate=BASE/'candidates'/('%02d_%03d'%(slot,ordinal));candidate.mkdir(parents=True,exist_ok=True)
    initial.BASE=candidate;pairing.BASE=candidate;native.BASE=candidate
    native.prepare_native50();module=pairing.MODULE;module.OUT=candidate;module.TMP=TMP/'DEVB_generator';module.TMP.mkdir(parents=True,exist_ok=True)
    rows=[dict(r)for r in design['rows']];rows[slot]=row;module.design=lambda:rows
    (candidate/'GEN').mkdir(exist_ok=True);save(candidate/'GEN/design.json',dict(rows=rows,seed=design['total_seed']))
    reference=candidate/'GEN/reference_paths';reference.mkdir(exist_ok=True)
    # Exact byte copies of immutable task-only empty-scene reference witnesses.
    import shutil
    for p in(STUDY/'viscdf_round24/GEN/reference_paths').glob('*'):
        if p.suffix not in('.json','.npz'):continue
        q=reference/p.name
        if not q.exists():shutil.copyfile(p,q)
        assert sha(q)==sha(p)
    try:module.run(slot)
    except RuntimeError as e:
        if not str(e).startswith(('Fixed scene seed exhausted feasibility generation','Fixed task empty-scene reference search exhausted:','Task endpoint has no1mm actual-mesh self/ground clearance:')):raise
        save(candidate/'outcome.json',dict(status='Unresolved within unchanged generator budget',reason=str(e),slot=slot,ordinal=ordinal));return
    result=json.loads((candidate/'GEN'/('%02d'%slot)/'result.json').read_text());save(candidate/'physical_scene.json',result);print('DEVB_PHYSICAL_CANDIDATE_COMPLETE',slot,ordinal,flush=True)
def certify(slot,ordinal):
    from paths31 import Geometry,Checker,Clock,Expired
    candidate=BASE/'candidates'/('%02d_%03d'%(slot,ordinal));p=candidate/'physical_scene.json';s=json.loads(p.read_text());scene=dict(s,native50_path_file=str(p.parent/'GEN'/('%02d'%slot)/'feasible_path.npz'))
    g=Geometry();clock=Clock(900);c=Checker(g,scene,clock);full=[];passed=True;reason=None
    with np.load(scene['native50_path_file'])as z:path=z['q'].copy()
    try:
        for a,b in zip(path[:-1],path[1:]):
            e=c.certify(a,b)
            if e is None:passed=False;reason='Physical v1 candidate failed additional complete native guard certificate';break
            full.extend(e[:-1])
        if passed:
            full=np.array(full+[path[-1]]);meta=c.summary(full);q=candidate/'full_guard_path.npz';np.savez_compressed(q,q=full);s.update(index=100+slot,slot=slot,ordinal=ordinal,certified=True,native50_path_file=str(q),native50_path_sha256=sha(q),path_file=str(q),path_sha256=sha(q),certification=meta,evaluation_only=True,known_route_not_for_online_planner=True);save(BASE/'accepted'/('%02d.json'%slot),s)
    except Expired:passed=False;reason='Additional certificate900 active seconds exhausted; unresolved'
    save(candidate/'full_guard_review.json',dict(certified=passed,reason=reason,slot=slot,ordinal=ordinal,active_s=clock.elapsed()));print('DEVB_CERTIFICATE_RESULT',slot,passed,flush=True)
def run():
    from host_control import process,gz_processes
    from paths31 import Clock
    assert not gz_processes();cfg=json.loads(DESIGN.read_text());clock=Clock(cfg['estimate']['active_wall_budget_s']);save(BASE/'started.json',dict(wall_ns=time.time_ns(),budget_s=43200,design_sha256=sha(DESIGN)));env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',LD_LIBRARY_PATH=str(ROOT/'devel/lib')+':/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu',TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP))
    def launch(action,slot,ordinal,python):
        pdir=BASE/'logs';pdir.mkdir(parents=True,exist_ok=True)
        with(pdir/('%02d_%03d_%s.log'%(slot,ordinal,action))).open('w')as log:
            p=subprocess.Popen([python,'-u',str(HERE/'devb31.py'),action,'--slot',str(slot),'--ordinal',str(ordinal)],cwd=WORKTREE,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);save(OUT/'HOST/offline_jobs'/('devb_'+str(slot)+'.json'),process(p.pid))
            while p.poll()is None:
                if clock.elapsed()>=clock.limit:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=30)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    return 'budget'
                time.sleep(1)
            return p.returncode
    def slot_run(slot):
        ordinal=0
        while clock.elapsed()<clock.limit:
            if(BASE/'accepted'/('%02d.json'%slot)).exists():return
            code=launch('generate',slot,ordinal,'/usr/bin/python3')
            if code=='budget':return
            if code:raise RuntimeError('dev-B generator auxiliary error; see preserved log')
            candidate=BASE/'candidates'/('%02d_%03d'%(slot,ordinal))
            if(candidate/'physical_scene.json').exists():
                code=launch('certify',slot,ordinal,'/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python')
                if code=='budget':return
                if code:raise RuntimeError('dev-B certificate auxiliary error; see preserved log')
            # Invalid task-only reference cannot improve by changing layout seeds.
            p=candidate/'outcome.json'
            if p.exists()and 'Fixed scene seed exhausted'not in json.loads(p.read_text())['reason']:return
            ordinal+=1
    errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:
        futures={pool.submit(slot_run,i):i for i in range(8)}
        for f in concurrent.futures.as_completed(futures):
            try:f.result()
            except Exception as e:errors.append(dict(slot=futures[f],reason=repr(e)))
    accepted=[json.loads(p.read_text())for p in sorted((BASE/'accepted').glob('*.json'))]
    save(BASE/'final_manifest.json',dict(scenes=accepted,total=len(accepted),target=8,active_wall_s=clock.elapsed(),budget_s=43200,errors=errors,design_sha256=sha(DESIGN),original_generator_unchanged=True,pairwise_exclusion_by_frozen_design=True,used_for_tuning=False,wall_ns=time.time_ns(),all_children_joined=True));print('DEVB_FINISHED',len(accepted),'errors',len(errors),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['register','run','generate','certify']);p.add_argument('--slot',type=int);p.add_argument('--ordinal',type=int);a=p.parse_args()
    register()if a.action=='register'else run()if a.action=='run'else generate(a.slot,a.ordinal)if a.action=='generate'else certify(a.slot,a.ordinal)
