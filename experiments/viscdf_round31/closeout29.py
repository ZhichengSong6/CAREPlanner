"""Freeze actual eight-way test decision and Round29-only monitoring summary."""
import collections,gzip
import numpy as np
from round26_common import *

def gate():
    gen=json.loads((OUT/'P1/GEN_summary.json').read_text());etp=json.loads((OUT/'P2/EtP_summary.json').read_text());disk=json.loads((DISK/'live.json').read_text())
    av=[]
    for name in('AV-R','AV-RG'):
        p=OUT/'qualification'/('RH_'+name+'.json');av.append(dict(mode=name,exists=p.exists(),qualified=json.loads(p.read_text())['qualified']if p.exists()else False))
    smokes=[json.loads(p.read_text())for p in(OUT/'SMOKE/qualified').glob('*.json')];no_leak=json.loads((OUT/'NOLEAK/R_GEN_result.json').read_text())
    order=sha(OUT/'PREREG/test_order.json')=='14891501332182c1d1d2f5fa1a69a25417da64d3cd0c6369cc7c3188d470cbaf';contract=sha(OUT/'PREREG/analysis_contract.json')=='e5c57129108b25af247f85d66d4ae2982bcbfb1bc8edfdc22c352911bf9083a4'
    append_path=OUT/'DR/EtP_qualified_build_append.json';append=json.loads(append_path.read_text())if append_path.exists()else{};active=json.loads((OUT/'ETP/active_build.json').read_text())
    build_appended=bool(append.get('qualified')and append.get('manifest_sha256')==active['manifest_sha256']and sha(append['manifest'])==active['manifest_sha256'])
    contact=[]
    for p in(OUT/'windows').glob('*/result.json'):
        r=json.loads(p.read_text())
        if r.get('moving_contact_frames',0):contact.append(p.parent.name)
    packages=[json.loads(p.read_text())for p in(OUT/'compression29').glob('*.json')if json.loads(p.read_text()).get('status')=='completed'];mean_core=float(np.mean([r['core_bytes']+r['audit_bytes']for r in packages]));mean=mean_core+sum(r.get('raw_logical_bytes',0)for r in packages)/len(packages);occupied=disk['project_upper_bytes'];projected=occupied+116*mean+14e9
    rows=[dict(number=1,passed=gen['automatic_test_gate_pass'],evidence='GEN%d/10; difficult%d/%d'%(gen['reached'],gen['hard_reached'],gen['hard_total'])),dict(number=2,passed=etp['qualified'],evidence='EtP valid%d/10; timeout%d/%d; signed p99%s'%(etp['valid'],etp['timeouts'],etp['admissions'],etp['signed_receipt_delay']['p99_s'])),dict(number=3,passed=all(r['qualified']for r in av),evidence=av),dict(number=4,passed=len(smokes)==16 and all(r['qualified']for r in smokes),evidence='16 actual untraced deployment smokes; all no-arm/no-motion'),dict(number=5,passed=not contact and not(OUT/'contact_stop.json').exists(),evidence=dict(contact_windows=contact)),dict(number=6,passed=order and contract and(OUT/'DR/EtP_qualified_build_append.json').exists(),evidence='Original order/analysis SHAs unchanged; qualified EtP build appended'),dict(number=7,passed=occupied+14e9<=100e9 and occupied<=92e9 and projected<=100e9,evidence=dict(current_upper_bytes=occupied,actual_mean_core_plus_audit_bytes=mean_core,conservative_mean_with_failed_full_raw_bytes=mean,failed_raw_scope='Observed retained logical full-minimum size; conservative, without hardlink deduction',projected_core_only_with_reserve_bytes=occupied+116*mean_core+14e9,remaining_windows=116,reserve_bytes=14e9,projected_total_with_reserve_bytes=projected)),dict(number=8,passed=no_leak['qualified'],evidence='Actual planning-node-only low-overhead armed R-GEN traces; no forbidden scenario/world access')]
    rows[5]['passed']=order and contract and build_appended
    from launch_evidence import counts
    starts=counts();save(OUT/'LC/current.json',starts)
    value=dict(qualified=all(r['passed']for r in rows),rows=rows,wall_ns=time.time_ns(),test_starts=sum(r['tag'].startswith('c639t')for r in starts['rows']),decision='No test windows; complete P6 and report'if not all(r['passed']for r in rows)else'All conditions passed',no_threshold_or_order_changes=True)
    save(OUT/'GATE/test.json',value);save(OUT/'DR/test_gate_final.json',value);print('GATE8',[(r['number'],r['passed'])for r in rows],flush=True);return value

def disk_summary():
    begin=json.loads((OUT/'DR/P0_reopen.json').read_text())['wall_ns'];end=time.time_ns();samples=[];scans=[]
    for p,target in [(DISK/'every_2s.jsonl',samples),(DISK/'whole_scans.jsonl',scans)]:
        for line in p.open():
            r=json.loads(line)
            if begin<=r.get('wall_ns',r.get('completed_wall_ns',0))<=end:target.append(r)
    if not samples:raise RuntimeError('No per-round disk heartbeat interval')
    upper=[r['project_upper_bytes']for r in samples if r.get('project_upper_bytes')is not None]
    output=dict(begin_wall_ns=begin,end_wall_ns=end,samples=len(samples),first_upper_bytes=next(r['project_upper_bytes']for r in samples if r.get('project_upper_bytes')is not None),peak_upper_bytes=max(upper),last_upper_bytes=upper[-1],max_record_gap_s=max(r.get('record_gap_s',0)or 0 for r in samples),max_whole_scan_age_s=max(r.get('whole_scan_age_s',0)or 0 for r in samples),max_whole_scan_duration_s=max((r.get('duration_s',r.get('whole_scan_duration_s',0))or 0 for r in scans),default=None),source_files=[dict(file=str(p),bytes=p.stat().st_size)for p in(DISK/'every_2s.jsonl',DISK/'whole_scans.jsonl')],scope='Only records between actual Round29 P0 authorization and this closeout. The resident monitor all-history peak is deliberately not substituted.')
    save(OUT/'DK/round29_summary.json',output);print('ROUND29_DISK',output['peak_upper_bytes']/1e9,output['max_record_gap_s'],flush=True);return output

def online_queries():
    groups=collections.defaultdict(list);sources=[]
    for p in(OUT/'decision_audit').glob('c639g*/published_decision_payloads.json.gz'):
        for r in json.loads(gzip.decompress(p.read_bytes()))['queries']:groups[(len(r['inputs_p_then_q']),tuple(r['head_ids']),r['role'])].append(r['model_ns']*1e-6)
        sources.append(dict(file=str(p),sha256=sha(p)))
    rows=[]
    for(batch,heads,role),values in sorted(groups.items()):rows.append(dict(batch=batch,heads=list(heads),role=role,n=len(values),p50_ms=float(np.percentile(values,50)),p99_ms=float(np.percentile(values,99)),max_ms=max(values)))
    value=dict(rows=rows,sources=sources,scope='Actual recorded forward model_ns only, before audit serialization, excluding backward/search/signoff. Not a whole selection-decision time and not an isolated new benchmark.')
    save(OUT/'SPD/native_forward_times29.json',value);return value

if __name__=='__main__':
    with allocation('Round29 closeout metadata, no Gazebo'):
        gate();disk_summary();online_queries()
