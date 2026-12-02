"""Enumerate actual regime transition call sites and their recorded episodes."""
import argparse,ast
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
from run_round8_regression import STUDY,load,save
from round18_protocol import stage,W
from round18_liveness import TAGS
from slow_motion_attribution import messages

def run(root):
 out=stage(root);file=W/'src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py';source=file.read_text();tree=ast.parse(source);sites=[]
 def walk(node,context=(),function=''):
  if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):function=node.name
  if isinstance(node,ast.If):context=context+(ast.get_source_segment(source,node.test),)
  if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='_transition_locked':
   sites.append(dict(line=node.lineno,function=function,target=ast.get_source_segment(source,node.args[0]) if node.args else '',reason=ast.get_source_segment(source,node.args[1]) if len(node.args)>1 else '',conditions=context))
  for child in ast.iter_child_nodes(node):walk(child,context,function)
 walk(tree);save(out/'lv/regime_transition_sites.json',sites)
 reports=[]
 for tag in TAGS:
  old=root/STUDY/'612_round17';m=load(next(old.glob('*/metrics/'+tag+'/metrics.json')));lo=m['clock']['arm_clock_ns'];hi=lo+60_000_000_000
  with ZipFile(old/'retained'/tag/'native_original.zip') as z:
   regime=list(messages(z,'regime_summary'));acq=list(messages(z,'visibility_acquisition_summary'))
  episodes=[];latest=None;start=lo;reason={}
  for t,f in regime:
   mode=f.get('mode',f.get('state','unknown'))
   if t<=lo:latest=mode;reason=f;continue
   if t>hi:break
   if mode!=latest:
    if latest is not None:episodes.append(dict(mode=latest,start_ns=start,end_ns=t,seconds=(t-start)/1e9,enter_fields=reason))
    latest=mode;start=t;reason=f
  if latest is not None:episodes.append(dict(mode=latest,start_ns=start,end_ns=hi,seconds=(hi-start)/1e9,enter_fields=reason))
  for e in episodes:
   if e['mode']=='REPAIR':
    data=[dict(at_ns=t,fields=f) for t,f in acq if e['start_ns']<=t<=e['end_ns']]
    e['acquisition']=data;e['last_acquisition']=data[-1] if data else None
  totals=Counter()
  for e in episodes:totals[e['mode']]+=e['seconds']
  reports.append(dict(tag=tag,mode_seconds=dict(totals),repair_entries=sum(e['mode']=='REPAIR' for e in episodes),repair_exits=sum(e['mode']=='REPAIR' and e['end_ns']<hi for e in episodes),episodes=episodes))
 save(out/'lv/repair_episodes.json',reports);print([(r['tag'],r['mode_seconds']) for r in reports])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
