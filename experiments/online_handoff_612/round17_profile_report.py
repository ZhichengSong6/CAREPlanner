"""Summarize debugger samples without calling wall snapshots CPU self-time."""
from collections import Counter
from pathlib import Path
import argparse
from run_round8_regression import load,save
from round17_protocol import stage


def subsystem(name):
    if name.split('@')[0]=='clock_gettime':return 'time read'
    if any(x in name for x in ('Openni','PointCloud','PointCloudHelper')):return 'depth plugin conversion/ROS point cloud'
    if any(x in name for x in ('Camera','Render','Ogre','GL','gl','nvidia')):return 'sensor rendering/readback'
    if any(x in name for x in ('send','epoll','poll','ros::','Transport','serialization')):return 'ROS transport/wait'
    if any(x in name for x in ('atan','cos','sin','memmove','memcpy')):return 'math/memory; caller attribution retained'
    if name=='clock_gettime':return 'time read'
    if 'lock_wait' in name or 'mutex' in name or 'futex' in name:return 'lock/wait'
    if 'Physics' in name or 'dWorld' in name:return 'physics'
    return 'unresolved/other'


def run(root):
    folder=stage(root)/'d_profile_parent';records=[]
    for file in sorted((folder/'stacks').glob('*/samples.json')):
        d=load(file)
        if not d.get('completed'):continue
        threads=[]
        for tid in d['selected_tids']:
            rows=[t for s in d['samples'] for t in s['threads'] if t['tid']==tid]
            heads=Counter(t['functions'][0] if t['functions'] else 'no_stack' for t in rows)
            callers=Counter(f for t in rows for f in set(t['functions']))
            states=Counter(t['state_before_interrupt'] for t in rows)
            threads.append(dict(tid=tid,samples=len(rows),states=dict(states),
                exclusive_head_top10=[dict(function=f,samples=n,percent=100*n/len(rows),subsystem=subsystem(f)) for f,n in heads.most_common(10)],
                nonexclusive_stack_presence_top10=callers.most_common(10)))
        records.append(dict(tag=file.parent.name,duration_wall_s=d['duration_wall_s'],
            debugger_pause_wall_s=d['debugger_pause_wall_s'],threads=threads,
            method=d['method'],limitations='Not perf CPU self-time: debugger pauses total included, head symbols may be unresolved, stack presence is nonexclusive. Separate instrumented measurement not task cohort.'))
    save(folder/'summary.json',dict(records=records))
    for r in records:
        print(r['tag'],r['duration_wall_s'],r['debugger_pause_wall_s'])
        for t in r['threads']:
            print(t['tid'],t['samples'],t['states'])
            for x in t['exclusive_head_top10']:print(x)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
