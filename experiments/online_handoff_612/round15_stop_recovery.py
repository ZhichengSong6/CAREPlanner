"""Attach actual replan starts and successor-owned nonzero commands to every retained stop."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from round15_execution_negatives import commands
from run_round8_regression import STUDY,load,save


def analyze(root):
    out=root/STUDY/'612_round15/mf';result=load(out/'summary.json');reports=[]
    for window in result['windows']:
        tag=window['tag'];sources=[p for n in (14,15) for p in (root/STUDY/('612_round'+str(n))).glob('*/metrics/'+tag+'/metrics.json')]
        if len(sources)!=1:raise ValueError('Ambiguous stop source '+tag)
        metric=load(sources[0]);starts=[int(r['ros_ns']) for r in metric['L1_L2']['actual_starts']];archive=next((root/'.runtime_tmp'/tag/'baseline/fixed/runtime').glob('*live_'+tag+'.zip'))
        with ZipFile(archive) as z:applications=commands(z)
        for event in window['events']:
            n=event['original']['native'];at=n.get('decision_ros_ns',n['stamp_ns']);owner=n['execution_stamp_ns'];start=min((s for s in starts if s>=at),default=None)
            after=[r for r in applications if r['command_ns']>=at and r['owner']!=owner and r['state']=='EXECUTING' and r['source']=='active_trajectory' and min(r['applied_max_rad_s'],r['requested_max_rad_s'])>1e-6]
            following=min(after,key=lambda r:r['command_ns']) if after else None
            event['recovery']=dict(next_actual_plan_start_ros_ns=start,next_actual_start_sim_s=(start-at)/1e9 if start else None,
                successor_first_nonzero=following,resume_nonzero_sim_s=(following['applied_ns']-at)/1e9 if following else None,
                scope='First actual plan start after stop; first different-owner nominal receiver application. Controlled brake commands do not satisfy recovery.')
        save(out/(tag+'.json'),window);reports.append(window)
    result['windows']=reports;save(out/'summary.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
