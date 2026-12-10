"""Registered development-only offline postprocessing; pauses during windows."""
import subprocess
from common32 import OUT,HERE,WORKTREE,save,sha,os,time
from p0_driver31 import environment
from host_control import process,gz_processes


def run(literal_cell_depth=False):
    if gz_processes():raise RuntimeError('Register before a new simulation allocation')
    identity=process(os.getpid())
    if identity is None or identity['pgid']!=os.getpid():raise RuntimeError('Own process group required')
    save(OUT/'HOST/offline_jobs'/('CUBE_literal_cell_depth.json' if literal_cell_depth else 'CUBE_followup.json'),identity)
    if literal_cell_depth:
        from common32 import ROOT
        checks=[]
        for cwd in (ROOT,WORKTREE):
            subprocess.run(['/usr/bin/python3',str(HERE/'test_cell_depth32.py')],cwd=cwd,env=environment(),check=True)
            checks.append(dict(cwd=str(cwd),passed=True))
        save(OUT/'CUBE/cell_depth_checks.json',dict(rows=checks,source_sha256=sha(HERE/'test_cell_depth32.py')))
        with (OUT/'CUBE/cube_cell_depth32.log').open('wb') as log:
            subprocess.run(['/usr/bin/python3','-u',str(HERE/'cube_cell_depth32.py')],cwd=WORKTREE,env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
        save(OUT/'CUBE/literal_cell_depth_completed.json',dict(wall_ns=time.time_ns(),all_subprocesses_joined=True,result_sha256=sha(OUT/'CUBE/CUBE1_literal_cell_depth.json')))
        print('LITERAL_FREE_CELL_DEPTH_COMPLETE',flush=True)
        return
    for script,destination in [('dev17_chronology32.py','P3/dev17_chronology.json'),('cube_paths32.py','CUBE/CUBE3_delta0.json')]:
        if (OUT/destination).exists():raise RuntimeError('Completed trial must not be overwritten')
        with (OUT/'CUBE'/(script+'.log')).open('wb') as log:
            subprocess.run(['/usr/bin/python3','-u',str(HERE/script)],cwd=WORKTREE,env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
    save(OUT/'CUBE/followup_completed.json',dict(wall_ns=time.time_ns(),all_subprocesses_joined=True,
        outputs=[dict(file=str(OUT/n),sha256=sha(OUT/n)) for n in ['P3/dev17_chronology.json','CUBE/CUBE3_delta0.json']]))
    print('CUBE_DEVELOPMENT_FOLLOWUP_COMPLETE',flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--literal-cell-depth',action='store_true');a=p.parse_args();run(a.literal_cell_depth)
