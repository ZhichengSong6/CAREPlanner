"""Serial fixed-order development windows; stop for evidence review, never retry."""
import argparse,json,subprocess,sys
from pathlib import Path
from round26_common import OUT,WORKTREE

def development(cohort,start):
    from register_windows import register
    rows=register(cohort)
    for i in range(start,10):
        print('DEVELOPMENT_BEGIN',cohort,i,rows[i]['generated_scene_index'],flush=True)
        for script,args in [('run_task29.py',[cohort,str(i)])]:
            subprocess.run([sys.executable,'-u','experiments/viscdf_round32/'+script,*args],cwd=WORKTREE,check=True)
        # Actual tag is obtained from its immutable prepared registration.
        candidates=[]
        for p in(OUT/'windows').glob('*/prepared.json'):
            r=json.loads(p.read_text())
            if r['index']==i and r['environment']['CARE_ROUND25_REGISTRATION_FILE']==str(OUT/'windows'/('preregistration_'+cohort+'.json')):candidates.append(r['tag'])
        if len(candidates)!=1:raise RuntimeError('Development index lacks one unique actual attempt')
        tag=candidates[0]
        subprocess.run([sys.executable,'-u','experiments/viscdf_round32/finalize_window.py',tag,'--closed-review'],cwd=WORKTREE,check=True)
        result=json.loads((OUT/'windows'/tag/'result.json').read_text())
        if not result['reached']:
            print('ATTRIBUTION_REVIEW_REQUIRED',cohort,i,tag,flush=True);raise SystemExit(42)
        subprocess.run([sys.executable,'-u','experiments/viscdf_round32/retention29.py',tag],cwd=WORKTREE,check=True)
        print('DEVELOPMENT_COMPLETE',cohort,i,tag,'arrival_s',result['arrival_sim_s'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cohort',choices=['GEN','ETP']);p.add_argument('--start',type=int,default=0);a=p.parse_args();development(a.cohort,a.start)
