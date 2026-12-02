"""Compact auditable per-link/bin holdout tables; enclosures never count as physical witnesses."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from round18_protocol import stage
from run_round8_regression import load,save

def received_header_tables(root):
 out=stage(root)/'s0';groups=defaultdict(Counter);outside=0;invalid=[]
 for file in sorted((out/'full_roles').glob('*.json')):
  row=load(file)
  if row['invalid']:
   invalid.append(dict(cohort=row['cohort_label'],index=row['index'],error=row['error']));continue
  outside+=bool(row.get('domain'))
  for cell in row['cells']:
   if cell['source']!='measured_header/measured':continue
   counts=groups[cell['link'],cell['bin']];counts['n']+=1
   if cell['upper_excess_m']<=1e-10:counts['pass']+=1
   elif cell['lower_excess_m']>1e-10:counts['confirmed']+=1
   else:counts['unresolved']+=1
 result=dict(rows=[dict(link=k[0],bin=k[1],**v) for k,v in sorted(groups.items())],
  outside_domain_trials=outside,invalid=invalid,
  source='Full original I1 measured_header/measured cells with physical settling tail; no command-origin allowance substituted for physical s.')
 save(out/'full_received_header_tables.json',result)
 return result

def run(root):
 out=stage(root)/'s0';groups=defaultdict(Counter);invalid=[]
 for file in sorted((out/'trials').glob('*.json')):
  r=load(file)
  if r['invalid']:invalid.append(dict(cohort=r['cohort'],index=r['index'],error=r['error']));continue
  for kind in ('physical','conservative','tracking'):
   by=defaultdict(list)
   for c in r[kind]:by[c['link'],c['bin']].append(c)
   for (link,b),cells in by.items():
    g=groups[kind,link,b];g['n']+=1
    if kind=='physical':
     counts=Counter()
     for c in cells:counts.update(c['counts'])
     state=next((x for x in ('confirmed_overrun','unresolved_enclosure','outside_domain') if counts[x]),'pass')
    elif kind=='conservative':state='pass' if all(c['passed'] for c in cells) else 'upper_exceeds'
    else:state=next((x for x in ('confirmed_overrun','unresolved_enclosure','outside_domain') if any(c['status']==x for c in cells)),'pass')
    g[state]+=1
 result=dict(invalid=invalid,rows=[dict(kind=k[0],link=k[1],bin=k[2],**v) for k,v in sorted(groups.items())])
 save(out/'report_tables.json',result)
 received_header_tables(root)
 for link in sorted({k[1] for k in groups}):
  print(link)
  for kind in ('physical','tracking','conservative'):
   print(kind,'; '.join('%d:%d/%d%s'%(b,g['pass'],g['n'],str(dict(g-Counter(n=g['n'],pass_=0))) if False else '') for (k,l,b),g in sorted(groups.items()) if k==kind and l==link))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
