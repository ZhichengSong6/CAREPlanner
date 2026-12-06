"""Two independent offline jobs under ONE parent-owned exclusive host lease.

Children enter pure calculation functions, not launchers or task windows.
The parent keeps the lease until every child and its owned worker group exits.
No Gazebo job can acquire that same lease while either calculation is active.
"""
import signal,subprocess,sys
from round25_common import *

def run():
    proof=json.loads((OUT/'TB_D2/filled/frame_equivalence.json').read_text())
    if not proof['passed']or proof['source_sha256']!=sha(WORKTREE/'experiments/viscdf_round25/filled_swept_frame.py'):
        raise RuntimeError('Current rigid-frame/filled-primitive equivalence checks required')
    maximum=json.loads((OUT/'TB_D2/filled/maximum_pruning_checks.json').read_text())
    if not maximum['passed']or maximum['source_sha256']!=sha(WORKTREE/'experiments/viscdf_round25/filled_swept_pruned.py'):
        raise RuntimeError('Current exact maximum-only equivalence checks required')
    seeded=json.loads((OUT/'TB_D2/filled/seeded_equivalence.json').read_text())
    if not seeded['passed']or seeded['source_sha256']!=sha(WORKTREE/'experiments/viscdf_round25/filled_swept_seeded.py')or seeded['build_sha256']!=sha(OUT/'TB_D2/filled/seeded_build.json'):
        raise RuntimeError('Current full-union seeded BVH equivalence checks required')
    if len(os.sched_getaffinity(0))<8:raise RuntimeError('Use separate offline runs on hosts with fewer than8 available CPUs')
    folder=OUT/'offline_batches'/str(time.time_ns());folder.mkdir(parents=True)
    jobs=[('GEN_native50','import generate_native50 as g;g.run()',WORKTREE/'experiments/viscdf_round25/generate_native50.py'),
          ('TB_D2','import filled_swept_seeded as b;b.run()',WORKTREE/'experiments/viscdf_round25/filled_swept_seeded.py')]
    children=[];handles=[];receipts=[]
    def interrupted(sig,frame):raise KeyboardInterrupt('Offline parent interrupted '+str(sig))
    for sig in(signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
    try:
        for name,code,source in jobs:
            logfile=folder/(name+'.log');handle=logfile.open('wb');handles.append(handle)
            p=subprocess.Popen([sys.executable,'-u','-c',code],cwd=WORKTREE,env=dict(os.environ),stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
            children.append(p);row=dict(name=name,pid=p.pid,parent_pid=os.getpid(),source=str(source),source_sha256=sha(source),
                entry=code,log=str(logfile),active=True,offline_only=True,new_physical_trials=0,started_wall_ns=time.time_ns())
            receipts.append(row);save(folder/(name+'.json'),row)
        save(folder/'lease.json',dict(parent_pid=os.getpid(),active=True,jobs=[r['name']for r in receipts],
            source_sha256=sha(__file__),CPU_workers_per_job=dict(GEN_native50=4,TB_D2=8),logical_CPUs_available=len(os.sched_getaffinity(0)),
            Gazebo_concurrent=False,formal_starts=0,nonformal_starts=0,scope='Parent owns the shared project host allocation lock for both complete offline calculations.'))
        while any(p.poll()is None for p in children):
            for p,row in zip(children,receipts):
                if row['active']and p.poll()is not None:
                    row.update(active=False,returncode=p.returncode,ended_wall_ns=time.time_ns());save(folder/(row['name']+'.json'),row)
                    print('Offline calculation ended',row['name'],p.returncode,flush=True)
            time.sleep(1.)
        for p,row in zip(children,receipts):
            if row['active']:row.update(active=False,returncode=p.returncode,ended_wall_ns=time.time_ns());save(folder/(row['name']+'.json'),row)
        if any(p.returncode for p in children):raise RuntimeError('Offline calculation failed; completed checkpoints preserved, no automatic restart: '+str([(r['name'],p.returncode)for r,p in zip(receipts,children)]))
    finally:
        for p in children:
            if p.poll()is None:
                os.killpg(p.pid,signal.SIGINT)
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        for f in handles:f.close()
        save(folder/'lease_ended.json',dict(parent_pid=os.getpid(),active=False,ended_wall_ns=time.time_ns(),
            jobs=[dict(name=r['name'],pid=p.pid,returncode=p.poll())for r,p in zip(receipts,children)]))
    print('Both offline calculations complete; host lease released',flush=True)

if __name__=='__main__':
    with allocation('Round25 combined independent offline calculations; no Gazebo'):run()
