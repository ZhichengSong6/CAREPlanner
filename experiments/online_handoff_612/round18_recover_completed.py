"""Recover a completed task whose post-run clock parser raised; never launch or repeat it."""
import argparse
from pathlib import Path
from round18_protocol import stage
from run_round8_regression import load,save
from run_round11_b import trial_score,tag_for

def run(root,series,tag):
 out=stage(root);folder=out/series
 candidates=[r for r in load(folder/'preregistration.json')['rows'] if tag_for(r,1)==tag]
 if len(candidates)!=1:raise ValueError('No unique registered completed exposure')
 row=candidates[0];native=load(root/'.runtime_tmp'/tag/'baseline/runs'/(tag+'.json'))
 if native['status']!='COMPLETE':raise ValueError('Native task did not complete')
 scored=trial_score(root,folder,row,tag)
 if not scored.get('armed') or not scored.get('archive_sha256'):raise ValueError('Incomplete actual task')
 scored.update(registered=row,runner_status=None,native_run_status='COMPLETE',
   recovery_reason='Native task completed; post-run parser rejected two equal-ROS cutoff receipts with reversed receipt order. The raw native clock record is unchanged.',
   postrun_scoring_recovered=True,log=str(folder/'logs'/(tag+'.log')))
 history=folder/'attempts'/(tag+'.json');old=load(history) if history.exists() else []
 if not any(r.get('tag')==tag for r in old):old.append(scored);save(history,old)
 from round15_execution_negatives import screen_window
 from score_hard_floor import score
 c=load(folder/'timing'/tag/'task_clock.json');lo=c['arm_clock_ns'];hi=lo+round(c['target_sim_duration_s']*1e9)
 negatives=screen_window(root,tag,study_number=18);floor=score(root,tag,out/'floor'/tag,interval_ns=(lo,hi))
 faults=[]
 if scored.get('moving_contact_frames',0):faults.append('contact')
 if negatives['online_stop']:faults.append('nominal_after_h_negative')
 if floor['d_min_m']<.005:faults.append('current_table_floor')
 if faults:save(out/'online_stop.json',dict(tag=tag,reasons=faults));raise RuntimeError('Global online stop')
 from round18_records import run as retain
 retain(root,tag);save(folder/'last_result.json',scored)
 print(tag,'recovered completed exposure','RTF',scored['rtf'],'d_min_mm',floor['d_min_m']*1000,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('series');p.add_argument('tag');a=p.parse_args();run(a.workspace,a.series,a.tag)
