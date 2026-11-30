"""Run the registered, diagnostic-only frozen/current-map follow-up controls."""
import argparse,fcntl,json
from pathlib import Path
from run_round11_b import run
from run_round8_regression import STUDY,load,immutable


def prepare(root):
    out=root/STUDY/'612_round13'
    rows=load(out/'xf/preregistration.json')['rows']
    extra=[dict(row,series='xf_conditions',group=group,diagnostic_prior=old_prior,
        prearm_accumulation=prearm) for group,old_prior,prearm in [('XF1',True,False),('XF2',False,True)] for row in rows]
    immutable(out/'xf_conditions/preregistration.json',dict(rows=extra,scope='diagnostic_only',
        caveats=['Frozen radii previously produced 1229 current-map cells, not historical 1227; retain that mismatch.',
                 'XF2 forwards real pre-arm rays with the unchanged 291-cell body prior; it is never release eligible.']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--group',choices=['XF1','XF2'],required=True)
    a=p.parse_args();prepare(a.workspace)
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        for repeat in (1,2,3):
            row=run(a.workspace,('xf_conditions',a.group,'014','baseline',repeat),study_number=13)
            print(json.dumps({key:row.get(key) for key in ('tag','valid','reason','rtf','strict_success','final_position_error_m')}),flush=True)
