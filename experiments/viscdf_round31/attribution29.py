"""Measured unsuccessful-window progress and explicit four-way attribution."""
import argparse,ast,csv,re,types,xml.etree.ElementTree as ET
import numpy as np
from round26_common import *
CATEGORIES={'no_progress':'规划器无进展','safety_stop':'安全停止','still_progressing':'到时仍在推进','facility':'设施问题'}

def inspect(tag):
    folder=OUT/'windows'/tag;result=json.loads((folder/'result.json').read_text());lo=result['clock']['arm_clock_ns'];hi=lo+60000000000
    source=Path(__file__).with_name('a1_oracle.py');tree=ast.parse(source.read_text());origin=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='origin');cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='Oracle');transform=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='transforms')
    scope=dict(np=np,JOINTS=JOINTS,FRAMES=['EE_link']);exec(compile(ast.Module(body=[origin,transform],type_ignores=[]),str(source),'exec'),scope)
    urdf=F0_SOURCE/'src/arm_description/urdf/Arm.urdf';xml=ET.parse(urdf).getroot();robot=types.SimpleNamespace(parts=[],parents={j.find('child').get('link'):j for j in xml.findall('joint')})
    phy=np.memmap(folder/'physics.bin',dtype=[('ns','<i8'),('states','<f8',28),('contacts','<u4')],mode='r');phy=phy[(phy['ns']>=lo)&(phy['ns']<=hi)]
    native=json.loads(Path(result['native_summary_path']).read_text());goal=np.asarray(native['goal_position']);error=np.linalg.norm(scope['transforms'](robot,np.ascontiguousarray(phy['states'][:,:7]))['EE_link'][:,:3,3]-goal,axis=1)
    best=float(error[0]);last=0.
    for t,e in zip(phy['ns'],error):
        if e<=best-.001:best=float(e);last=(int(t)-lo)*1e-9
    events={};holds=[];raw=Path(result['raw_run_directory']);source_csv=raw/'local_planner_summary.csv'
    for r in csv.DictReader(source_csv.open()):
        t=int(r['%time'])
        if not lo<=t<=hi:continue
        fields=dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)',','.join([r.get('field.data','')]+r.get(None,[]))));event=fields.get('event','missing');events[event]=events.get(event,0)+1
        if'hold'in event:holds.append(dict(time_s=(t-lo)*1e-9,fields=fields))
    evidence=dict(tag=tag,last_progress_1mm_s=last,initial_error_cm=float(error[0]*100),best_error_cm=float(error.min()*100),last_hold_event=holds[-1]if holds else None,last_hold_scope='Actual native planner event names containing hold; no such event remains null. Tracker idle/hold emissions are separately recorded.',native_events=events,native_counts={k:native.get(k)for k in('commit_count','final_gcdf_unsafe_rejection_count','verification_unsafe_rejection_count','execution_vbc_records')},native_csv_sha256=sha(source_csv),physical_sha256=sha(folder/'physics.bin'),q_phase='1ms pre-update q; no timestamp shift',d_min_mm=result['d_min_m']*1000,contacts=result['moving_contact_frames'],continuations=result['original_continuations'])
    save(folder/'progress_attribution_evidence.json',evidence);return evidence

def confirm(tag,category,explanation):
    evidence=inspect(tag);folder=OUT/'windows'/tag;r=json.loads((folder/'result.json').read_text());q=json.loads((folder/'record_qualification.json').read_text())
    if r['reached']or not r['valid']or not q['qualified']:raise RuntimeError('Requires one valid, qualified unsuccessful result')
    if category not in CATEGORIES or len(explanation)<20:raise RuntimeError('Explicit evidence-based four-way reason required')
    cause=dict(tag=tag,checked=True,primary=category,primary_name=CATEGORIES[category],explanation=explanation,facility_failure=category=='facility',evidence=evidence,valid_result_is_final=True,experiment_retry_forbidden=True,postcollection_issue=(OUT/'aux_deviations'/(tag+'.json')).exists())
    immutable(OUT/'failure_causes'/(tag+'.json'),cause);print('ATTRIBUTION_CONFIRMED',tag,CATEGORIES[category],evidence['last_progress_1mm_s'],flush=True)
if __name__=='__main__'and '--infrastructure-check'in __import__('sys').argv:
    from infrastructure_check31 import entry
    entry('attribution29',__import__('sys').argv[1:]);raise SystemExit(0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--category',choices=list(CATEGORIES));p.add_argument('--explanation');a=p.parse_args()
    if a.category:confirm(a.tag,a.category,a.explanation)
    else:print(json.dumps(inspect(a.tag),ensure_ascii=False))
