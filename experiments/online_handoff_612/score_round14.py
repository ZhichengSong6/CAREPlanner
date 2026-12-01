"""Score complete Round 14 physics windows; low RTF is never converted into a release pass."""
import argparse,fcntl,json,time,traceback
from pathlib import Path
from run_round8_regression import STUDY,load,save
from score_round11_b import score
from round14_hold_ledger import ledger


def collect(root):
    out=root/STUDY/'612_round14';results=[]
    for stage in ('c','g','h'):
        directory=out/stage
        for file in sorted((directory/'attempts').glob('*.json')):
            completed=[x for x in load(file) if x.get('armed') and x.get('rtf')]
            if not completed:continue
            entry=completed[-1];tag=entry['tag'];dest=directory/'metrics'/tag/'metrics.json'
            try:
                started=time.monotonic()
                if not dest.exists():score(root,directory,entry,allow_diagnostic=True)
                l=ledger(root,tag)
                row=dict(tag=tag,metrics=str(dest),ledger_near_s=l['near_static_s'],ledger_unattributed_s=l['unattributed_s'],elapsed_wall_s=time.monotonic()-started)
            except Exception as error:
                row=dict(tag=tag,error=str(error),traceback=traceback.format_exc())
            results.append(row);save(out/'score_progress.json',results);print(json.dumps(row),flush=True)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args()
    with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);collect(a.workspace)
