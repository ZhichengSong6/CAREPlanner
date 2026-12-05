"""Fixed enrollment rule for actual boundary segments, with closed scoring.

Every segment uses a fresh output-chain enrollment, eliminating reuse/setup
lease episodes from stimulus issuance. All attempted/ineligible/failed fixtures
remain in evidence. Stop at the first whole batch reaching the enrolled minimum;
never enlarge the denominator to dilute false triggers after an adverse result.
"""
import argparse,json,subprocess,sys,time
from round24_common import *
from run_s3_batches import compact

def run(total,batch):
    identity=sha(OUT/'P3/final_build.json');folder=OUT/'P3/S2/boundary';batches=folder/'batches';batches.mkdir(parents=True,exist_ok=True)
    while True:
        count=len(list((folder/'trials').glob('*.json')))
        subprocess.run([sys.executable,str(WORKTREE/'experiments/viscdf_round24/assess_s2_boundary.py')],check=True)
        result=json.loads((folder/'result.json').read_text())
        if result['final_build_sha256']!=identity or sha(OUT/'P3/final_build.json')!=identity:raise RuntimeError('Never pool boundary builds')
        if result['independent_in_band']>=total:
            if not result['qualified']:raise RuntimeError('Boundary enrollment complete but false-trigger/material requirement failed; no denominator dilution')
            return
        target=count+batch;began=time.time_ns()
        child=subprocess.run([sys.executable,str(WORKTREE/'experiments/viscdf_round24/s2_boundary_production.py'),'--attempts',str(target)])
        record=dict(began_wall_ns=began,ended_wall_ns=time.time_ns(),previous_attempts=count,target_attempts=target,completed_attempts=len(list((folder/'trials').glob('*.json'))),returncode=child.returncode,final_build_sha256=identity,independent_fresh_enrollment_per_segment=True)
        save(batches/(str(began)+'.json'),record)
        with allocation('Closed S2 boundary source streams lossless storage'):compact(('S2_boundary',))
        if child.returncode:raise RuntimeError('Boundary batch stopped; retain and diagnose physical/setup evidence before any retry')
        if record['completed_attempts']!=target:raise RuntimeError('Missing attempted boundary trial summaries')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--minimum',type=int,default=1000);p.add_argument('--batch',type=int,default=20);a=p.parse_args();run(a.minimum,a.batch)
