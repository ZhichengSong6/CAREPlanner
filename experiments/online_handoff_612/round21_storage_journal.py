"""Persist every two-second conservative storage observation; read-only to control."""
import argparse,json,os,time
from pathlib import Path
from round21_protocol import stage,enabled

def run(root):
 enabled('CARE_ROUND21_STORAGE_JOURNAL');out=stage(root)/'disk';out.mkdir(exist_ok=True);source=root/'outputs/storage_budget_20261202/live.json';dest=out/'upper_every_2s.jsonl';last=None;peak=0;n=0
 while True:
  now=time.time_ns()
  try:
   x=json.loads(source.read_text());last=x;row=dict(journal_wall_ns=now,source_age_ns=now-x['wall_ns'],**x)
  except (FileNotFoundError,json.JSONDecodeError) as e:
   row=dict(journal_wall_ns=now,source_read_error=type(e).__name__,last_upper_bytes=None if last is None else last['project_upper_bytes'])
  with dest.open('a') as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
  if 'project_upper_bytes' in row:peak=max(peak,row['project_upper_bytes'])
  n+=1;tmp=out/'upper_peak.tmp';tmp.write_text(json.dumps(dict(samples=n,peak_upper_bytes=peak,last=row),indent=2));os.replace(tmp,out/'upper_peak.json');time.sleep(2)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
