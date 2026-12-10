"""Replay original Round26 table algorithms, redirecting every writer to Round29."""
import subprocess,sys
from round26_common import *

CODE=r'''
import json,sys
from pathlib import Path
import paper_tables,statistics26,paper_bundle
from round26_common import OUT,save,sha
destination=Path(sys.argv[1]);before=json.loads((OUT/'PKG/v0/manifest.json').read_text())
reference={r['name']:sha(r['file'])for r in before['outputs']}
Original=paper_tables.Package
class Redirected(Original):
 def __init__(self):
  super().__init__();self.folder=destination
paper_tables.Package=Redirected
def redirect(path,value):
 path=Path(path)
 try:relative=path.relative_to(OUT)
 except ValueError:raise RuntimeError('Unexpected historical writer outside original round: '+str(path))
 save(destination/'writer_receipts'/relative,value)
statistics26.save=redirect;paper_bundle.save=redirect
paper_tables.run()
after=json.loads((destination/'manifest.json').read_text())
checks=[]
for row in after['outputs']:
 checks.append(dict(name=row['name'],reference_sha256=reference[row['name']],recomputed_sha256=sha(row['file']),equal=reference[row['name']]==sha(row['file'])))
 if not checks[-1]['equal']:raise RuntimeError('Original table replay differs: '+row['name'])
for row in before['outputs']:
 if sha(row['file'])!=reference[row['name']]:raise RuntimeError('Historical output was modified')
newstats=json.loads((destination/'writer_receipts/STAT/results.json').read_text())
if newstats!=json.loads((OUT/'STAT/results.json').read_text()):raise RuntimeError('Historical statistic replay differs')
save(destination/'verification.json',dict(passed=True,checks=checks,historical_outputs_unchanged=True,all_statistics_recomputed=True))
'''

def run():
    destination=OUT/'PKG/v2/historical';destination.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONPATH=str(WORKTREE/'experiments/viscdf_round26')+':'+str(WORKTREE/'experiments/viscdf_round25'))
    with (destination/'rebuild.log').open('w')as f:subprocess.run(['/usr/bin/python3','-u','-c',CODE,str(destination)],cwd=WORKTREE,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    return json.loads((destination/'manifest.json').read_text())
if __name__=='__main__':run()
