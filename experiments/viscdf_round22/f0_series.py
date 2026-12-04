"""Serial authorized F0-only fallback; every next start follows measured score."""
import json
from pathlib import Path
import subprocess
import sys
from common import ROOT,WORKTREE,OUT,save


def run():
    rows=json.loads((OUT/'windows/preregistration.json').read_text())['rows']
    for index in (11,12,13,14):
        if (OUT/'global_stop.json').exists():raise RuntimeError('Global stop retained; no subsequent task')
        row=rows[index];scene={'baseline':'e','detour_box':'d','nonblocking_box':'n'}[row['scene']]
        tag='c632f0'+row['case']+scene+'1'
        for stage,command in [
          ('window',[sys.executable,str(WORKTREE/'experiments/viscdf_round22/harness/round22_windows.py'),'launch',str(index)]),
          ('score',[sys.executable,str(WORKTREE/'experiments/viscdf_round22/window_score.py'),tag]),
          ('storage',[sys.executable,str(WORKTREE/'experiments/viscdf_round22/window_storage.py'),tag])]:
            print(tag,stage,flush=True)
            with Path('/tmp/care_round22_'+tag+'_'+stage+'.log').open('wb') as log:
                subprocess.run(command,cwd=WORKTREE,stdout=log,stderr=log,check=True)
            if stage=='score':
                result=json.loads((OUT/'windows'/tag/'result.json').read_text())
                if not result['safety_pass'] or not result['S6_passed'] or (OUT/'global_stop.json').exists():
                    raise RuntimeError('Measured safety/S6 failed; remaining windows forbidden')
        print(tag,'complete',flush=True)


if __name__=='__main__':run()
