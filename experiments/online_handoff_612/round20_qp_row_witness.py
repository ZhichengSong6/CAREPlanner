"""Scalar row IIS and measured-start context for a selected family conflict."""
import argparse,json,re
from pathlib import Path
import numpy as np
from round20_protocol import stage
from round13_qp_conflicts import conflicts
from round17_qp_report import family
from round18_s0 import current_table
from round20_impact import at
from run_round8_regression import load,save,digest

def run(root,tag,name):
 out=stage(root);files=list((root/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime').glob('*/'+name))
 if len(files)!=1:raise ValueError('Need unique matrix')
 file=files[0];p=load(file);r=conflicts(p);nq=p['A']['shape'][0];nz=p['P']['shape'][0]-nq
 for row in r['conflicts']:
  row['family']=family(row,p)
  if row['kind']=='box':
   i=row['index'];row['variable']=dict(kind='q',k=i//7+1,j=i%7) if i<nq else dict(kind='u',k=(i-nq)//7,j=(i-nq)%7) if i<2*nq else dict(kind='material_abs_velocity',k=(i-nz)//7,j=(i-nz)%7) if i>=nz else dict(kind='cdf_or_repair_slack',offset=i-2*nq)
 _,table=current_table(root);links=list(table['links']);trace=[]
 for line in (out/'retained'/tag/'native_events.jsonl').open():
  event=json.loads(line);text=event['text']
  if '[LV3_SPEED_ROW]' not in text:continue
  f=dict(re.findall(r'(\w+)=([^\s]+)',text))
  if int(f['query_ns'])!=p['query_stamp_ns']:continue
  l=f['link'];proxy=float(abs(np.array(p['initial_velocity']))@np.array(table['links'][l]['lever_m']));lookup=at(table,l,proxy)
  trace.append(dict(link=l,k=int(f['k']),logged_d0_m=float(f['d0_m']),r_initial_m=lookup.get('r_m'),proxy_initial_mps=proxy,logged_cap_mps=float(f['applied_cap_mps']),logged_original_cap_mps=float(f['original_cap_mps']),B_cap_mps=float(f['maximum_braking_cap_mps']),map_version=int(f['map_version']),map_ns=int(f['map_ns']),source_text=text))
 r.update(source=str(file),source_sha256=digest(file),initial_q=p['initial_q'],initial_velocity=p['initial_velocity'],matching_speed_rows=trace,
  scope='Selected scalar deletion-minimal subsystem of actual matrix; source q/dq metadata retained. Logged d0 has original console precision; no more precision claimed.')
 dest=out/'lv3/row_iis'/tag/(file.stem+'.json');save(dest,r);print(tag,file.name,'scalar IIS',[(x['kind'],x['index'],x['family'],x.get('variable')) for x in r['conflicts']],'context rows',len(trace),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');p.add_argument('name');a=p.parse_args();run(a.workspace,a.tag,a.name)
