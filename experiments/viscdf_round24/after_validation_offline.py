"""Wait for the currently authorized physical cohort cleanup, then offline only.

No Gazebo launch, deletion, model fitting, parameter correction or task approval.
The dispatcher exits on any failed check; all step output remains in one log.
"""
import json,subprocess,time
from round24_common import *

def ready():
    trials=list((OUT/'TB2/V3/trials').glob('*.json'))
    sessions=sorted((OUT/'TB2/V3/sessions').iterdir())
    if len(trials)!=480 or not sessions:return False
    last=sessions[-1]
    return (last/'session_complete.json').exists() and (last/'cleanup.json').exists() and not json.loads((last/'cleanup.json').read_text())['remaining']

if __name__=='__main__':
    while not ready():time.sleep(1)
    commands=[['/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python','experiments/viscdf_round24/assess_validation.py','V3'],
        ['/usr/bin/python3','experiments/viscdf_round24/build_native.py','trajectory_vbc_selector_temporal_cluster_node'],
        ['/usr/bin/python3','experiments/viscdf_round24/audit_incremental.py'],
        ['/usr/bin/python3','experiments/viscdf_round24/enroll_observation_modes.py'],
        ['/usr/bin/python3','experiments/viscdf_round24/harness/round24_windows.py','prepare','30']]
    for args in commands:
        print('OFFLINE NEXT',args,flush=True);subprocess.run(args,cwd=WORKTREE,check=True)
    print('OFFLINE STAGING COMPLETE; R-C NOT LAUNCHED',flush=True)
