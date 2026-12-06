"""Run one fixed index, finalize evidence, and never retry its result here."""
import argparse,subprocess,sys
from round25_common import *

def run(index,attempt,cohort='AVR'):
    os.environ['CARE_ROUND25_COHORT']=cohort
    from register_windows import registration_file
    reg=json.loads(registration_file(cohort).read_text());row=reg['rows'][index]
    if row.get('generated_scene_index')is not None and row.get('report_group')not in('GEN-DEV','R-GEN'):raise RuntimeError('Test task forbidden')
    here=Path(__file__).resolve().parent
    subprocess.run([sys.executable,'-u',str(here/'harness/round25_windows.py'),'launch',str(index),'--attempt',str(attempt)],check=True,cwd=WORKTREE)
    sys.path.insert(0,str(here/'harness'));sys.path.extend([str(WORKTREE/'experiments/viscdf_round22/harness'),
        str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'),str(ROOT/'.worktrees/online-planner-612/scripts')])
    from run_round11_b import tag_for
    tag=tag_for(row,attempt)
    subprocess.run([sys.executable,'-u',str(here/'finalize_window.py'),tag],check=True,cwd=WORKTREE)
    result=json.loads((OUT/'windows'/tag/'result.json').read_text())
    if result['reached']:
        for action in('prepare','replay','retire'):
            subprocess.run([sys.executable,'-u',str(here/'current_retention.py'),action,tag],check=True,cwd=WORKTREE)
    else:
        save(OUT/'pending_attribution'/(tag+'.json'),dict(tag=tag,valid_result_is_final=True,automatic_retry_forbidden=True,
            next_step='Review actual native planner/selector and observation evidence; preserve full minimum raw until checked attribution.'))
    print('Registered index finalized',index,tag,'reached',result['reached'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('index',type=int);p.add_argument('--attempt',type=int,default=1);p.add_argument('--cohort',choices=['AVR_A','AVG','AVRG','GEN'],default='AVR_A');a=p.parse_args();run(a.index,a.attempt,a.cohort)
