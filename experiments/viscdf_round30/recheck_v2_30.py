"""Execute the original v2 entrypoint with every writer redirected, then compare.

No copied summary or output hash is accepted as a recomputation. Original v2
functions run on original retained inputs; all23 produced table bytes must
equal the frozen reference. Historical source/output paths remain untouched.
"""
import subprocess,sys
from common30 import *
CODE=r'''
import importlib,json,sys
from pathlib import Path
import package29,historical_rebuild29
from round26_common import OUT,save,sha
destination=Path(sys.argv[1]);expected=json.loads((OUT/'PKG/v2/manifest.json').read_text())
original_save=save
def redirected(path,value):
 path=Path(path)
 if path==destination or destination in path.parents:target=path
 else:
  try:target=destination/path.relative_to(OUT)
  except ValueError:raise RuntimeError('Unexpected original-v2 writer '+str(path))
 original_save(target,value)
for name in ['package29','historical_rebuild29','package28','summary29','etp_summary29','etp_metrics29','hold_events29','paper_bundle','host_metrics','host_monitor']:
 module=importlib.import_module(name)
 if hasattr(module,'save'):module.save=redirected
Parent=package29.Package
class Redirected(Parent):
 def __init__(self):
  super().__init__();self.folder=destination/'PKG/v2';self.folder.mkdir(parents=True,exist_ok=True)
package29.Package=Redirected
historical_rebuild29.OUT=destination
package29.run()
rows=[]
for r in expected['outputs']:
 p=destination/'PKG/v2'/(r['name']+'.json');actual=sha(p)
 rows.append(dict(name=r['name'],reference=r['sha256'],recomputed=actual,equal=actual==r['sha256']))
 if actual!=r['sha256']:raise RuntimeError('Recomputed table differs '+r['name'])
for r in expected['inputs']+expected['outputs']:
 if sha(r['file'])!=r['sha256']:raise RuntimeError('Original protected input/output modified '+r['file'])
original_save(destination/'result.json',dict(qualified=True,tables=rows,all23_recomputed=True,original_inputs_outputs_unchanged=True,original_entrypoint=str(Path(package29.__file__)),original_entrypoint_sha256=sha(package29.__file__)))
print('P0_ORIGINAL_V2_RECOMPUTE_PASS',len(rows),flush=True)
'''
def run():
    destination=OUT/'DK/paper_recheck';destination.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONPATH=str(WORKTREE/'experiments/viscdf_round29')+':'+str(WORKTREE/'experiments/viscdf_round24')+':'+str(WORKTREE/'experiments/viscdf_round23')+':/opt/ros/noetic/lib/python3/dist-packages:'+str(ROOT/'devel/lib/python3/dist-packages'),MKL_NUM_THREADS='2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',LD_LIBRARY_PATH=str(ROOT/'devel/lib')+':/opt/ros/noetic/lib:/opt/ros/noetic/lib/x86_64-linux-gnu',TMPDIR=str(TMP),TMP=str(TMP),TEMP=str(TMP))
    TMP.mkdir(parents=True,exist_ok=True)
    with(destination/'entrypoint.log').open('w')as f:subprocess.run(['/usr/bin/python3','-u','-c',CODE,str(destination)],cwd=WORKTREE,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    r=json.loads((destination/'result.json').read_text());assert r['qualified'];print('V2_RECHECK',len(r['tables']),flush=True)
if __name__=='__main__':run()
