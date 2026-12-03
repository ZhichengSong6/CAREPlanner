"""Latch the existing passive two-second storage upper, without control authority."""
import argparse,json,os,time
from pathlib import Path

def run(root):
 if os.environ.get('CARE_STORAGE_PEAK_JOURNAL')!='true':raise RuntimeError('Peak journal defaults off')
 folder=root/'outputs/storage_budget_20261202';dest=folder/'peak_upper_from_round20_closeout.json'
 first=time.time_ns();value=json.loads(dest.read_text()) if dest.exists() else dict(start_wall_ns=first,peak_upper_bytes=0,samples=0,scope='Conservative filesystem-growth upper, starting only at this journal installation. Earlier instantaneous peak cannot be recovered from overwritten live observations.')
 while True:
  try:
   x=json.loads((folder/'live.json').read_text());value['samples']+=1;value['last_wall_ns']=x['wall_ns']
   if x['project_upper_bytes']>value['peak_upper_bytes']:value.update(peak_upper_bytes=x['project_upper_bytes'],peak_wall_ns=x['wall_ns'])
   tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');os.replace(tmp,dest)
  except (FileNotFoundError,json.JSONDecodeError):pass
  time.sleep(2)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
