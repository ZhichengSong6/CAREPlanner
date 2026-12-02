"""Sequential registered diagnostics; finish derivatives before the next task."""
import argparse,os
from pathlib import Path
from round18_protocol import enabled
from round18_guard_windows import execute
from round18_derive import run as derive
from run_round11_b import tag_for
from run_round8_regression import load
from round18_protocol import stage

def run(root):
 enabled('CARE_ROUND18_RUN_SEQUENCE')
 execute(root,'SMOKE0')
 from round18_duplicate_bags import run as duplicates
 duplicates(root)
 for group,repeat in [('WLV0',1),('WLV',1),('WLV',2),('WLV',3)]:
  execute(root,group,repeat)
  folder=stage(root)/'windows_lv_guard'
  row=next(r for r in load(folder/'preregistration.json')['rows'] if r['group']==group and r['repeat']==repeat)
  history=load(folder/'attempts'/(tag_for(row,1)+'.json'));tag=history[-1]['tag']
  affinity=os.sched_getaffinity(0)
  try:
   os.sched_setaffinity(0,set(range(8)));derive(root,tag)
  finally:os.sched_setaffinity(0,affinity)
  print('COMPLETE_GROUP_MEMBER',group,repeat,tag,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
