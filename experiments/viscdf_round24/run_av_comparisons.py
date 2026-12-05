"""Run the fixed AV cohorts serially through existing launch/evidence gates.

No retry policy, task replacement or gate override. Only the first actual valid
window counts. Any failure stops the dispatcher for evidence-based review.
"""
import json,os,subprocess,sys
import numpy as np
from round24_common import *

def step(script,*args):
    cmd=['/usr/bin/python3','experiments/viscdf_round24/'+script,*map(str,args)]
    print('NEXT',cmd,flush=True);subprocess.run(cmd,cwd=WORKTREE,check=True)

def storage(tag):
    step('pack_completed_maps.py',tag);step('compress_sensor_journals.py',tag);step('compress_contacts.py','--round24')
    r=json.loads((OUT/'windows'/tag/'result.json').read_text())
    if r['reached'] and r['safety_pass']:
        packet=OUT/'current_retention'/tag
        if not (packet/'retired.json').exists():
            for action in ('prepare','replay','retire'):step('current_retention.py',action,tag)
    else:print('Full anomalous minimum raw retained',tag,flush=True)
    step('remove_duplicate_csv.py',tag)
    step('archive_inactive_roslogs.py')

def cohort(indices):
    from harness.round24_windows import registered_deployment
    _,rows=registered_deployment();results=[]
    for i in indices:
        row=rows[i];tag=row['tag'] if 'tag'in row else None
        # Derive the same tag as the existing immutable launcher.
        sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round22/harness'))
        from run_round11_b import tag_for
        tag=tag_for(row,1);folder=OUT/'windows'/tag
        if not (folder/'launch_return.json').exists():
            step('harness/round24_windows.py','prepare',i)
            step('harness/round24_windows.py','launch',i)
        if not (folder/'record_qualification.json').exists():step('finalize_window.py',tag)
        r=json.loads((folder/'result.json').read_text());q=json.loads((folder/'record_qualification.json').read_text())
        if not r['valid'] or not r['safety_pass'] or not q['qualified'] or (OUT/'online_stop.json').exists():raise RuntimeError('Window gate failed; no later task launched')
        results.append(r);storage(tag)
    return results

def run():
    first=OUT/'windows/first_task_disk.json'
    if not first.exists() and json.loads((DISK/'live.json').read_text())['project_upper_bytes']>75_000_000_000:raise RuntimeError('First formal75GB gate not met')
    avn=cohort(range(9))
    from cf_tb1 import NEW
    control=[json.loads((R23/'windows'/tag/'result.json').read_text()) for tag in NEW]
    reached=sum(r['reached'] for r in avn);old_reached=sum(r['reached'] for r in control)
    pair=[(a['arrival_sim_s'],b['arrival_sim_s']) for a,b in zip(avn,control) if a['reached'] and b['reached']]
    ratio=None if not pair else float(np.median([a for a,b in pair])/np.median([b for a,b in pair]))
    permitted=reached<old_reached or (ratio is not None and ratio>=1.3)
    save(OUT/'qualification/AVA_CONDITION.json',dict(qualified=bool(permitted),AVN_arrivals=reached,F0L_arrivals=old_reached,matched_success_median_time_ratio=ratio,criterion='At least one fewer arrival or matched reached-task median time at least1.3x; tasks and first valid results fixed',AVN_results_sha256=[sha(OUT/'windows'/r['tag']/'result.json') for r in avn]))
    if permitted:cohort(range(9,18))
    else:print('在这批任务上，观察点搜索没有可测的作用；不跑 AV-A 正式组。',flush=True)

if __name__=='__main__':
    sys.path[:0]=[str(WORKTREE/'experiments/viscdf_round24/harness'),str(WORKTREE/'experiments/viscdf_round23')]
    run()
