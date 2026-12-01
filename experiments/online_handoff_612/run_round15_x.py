"""Reproduce the two original diagnostic stacks with matched priors and declared physics pacing."""
import argparse,fcntl,json
from pathlib import Path
from run_round8_regression import STUDY,load,immutable
from run_round11_b import run


def prepare(root):
    out=root/STUDY/'612_round15';out.mkdir(parents=True,exist_ok=True)
    sources={'XF1n':('612_round13/c/native_xf.json','612_round13/xf_conditions/preregistration.json','XF1'),
             'M1s':('612_round14/c/native.json','612_round14/c/preregistration.json','M1')}
    rows=[]
    for group,(native,registration,oldgroup) in sources.items():
        entry=load(root/STUDY/native);file='native_xf.json' if group=='XF1n' else 'native_m1.json'
        immutable(out/'c'/file,entry)
        pipeline=root/'.runtime_tmp/c625_build'/entry['pipeline'];pipeline.mkdir(parents=True,exist_ok=True)
        previous=Path(entry['source_tree']).parent
        # Round14 registered pipeline has a separate link root for safety binaries.
        prior=(root/'.runtime_tmp/c623_build/phase_e' if group=='XF1n' else root/'.runtime_tmp/c624_build'/entry['pipeline'])
        for name,target in [('tree',Path(entry['source_tree'])),('native',prior/'native'),('safety',prior/'safety')]:
            if name=='safety' and group=='XF1n':continue # Legacy binaries are in the native manifest; no calibrated overlay is used.
            link=pipeline/name
            if not link.exists() and not link.is_symlink():link.symlink_to(target.resolve(strict=True),target_is_directory=True)
        old=load(root/STUDY/registration)['rows']
        for repeat in (1,2,3):
            r=next(x for x in old if x['group']==oldgroup and x['repeat']==repeat)
            row=dict(r,round=15,series='x',group=group,native_record=file,diagnostic=True,
                kinematic_bounds=False,near_guard=False,pipeline_trace=False,all_free_hints=False,request_recovery=False)
            if group=='M1s':row['physics_rate_hz']=700.
            rows.append(row)
    immutable(out/'x/preregistration.json',dict(rows=rows,scope='All diagnostic; stop only on contact or post-negative nominal continuation'))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--group',choices=['XF1n','M1s'],required=True);p.add_argument('--repeat',type=int,required=True);a=p.parse_args();prepare(a.workspace)
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=run(a.workspace,('x',a.group,'014','baseline',a.repeat),study_number=15)
        print(json.dumps(result),flush=True)
        if result.get('moving_contact_frames',0)>0:raise RuntimeError('Contact: stop all online windows')
        if result.get('native_locked_prior_cells')!=[1227]:raise RuntimeError('Void X window: expected native 1227-cell prior')
        if a.group!='XF1n':
            from round15_execution_negatives import screen_window
            if screen_window(a.workspace,result['tag'])['online_stop']:raise RuntimeError('Nominal motion after predicted<h negative: stop online windows')
