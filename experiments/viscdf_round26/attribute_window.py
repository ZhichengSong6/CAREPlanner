"""Record an explicitly reviewed failure cause, then verify paper retention.

No automatic cause choice, valid-result retry or experiment is implemented.
The caller must supply the primary category and evidence-based explanation.
"""
import argparse,csv,io,zipfile
from collections import Counter
from round26_common import *


def run(tag,primary,explanation):
    folder=OUT/'windows'/tag;result_path=folder/'result.json';qual=folder/'record_qualification.json'
    result=json.loads(result_path.read_text());qualified=json.loads(qual.read_text())
    if result['reached']or not result['valid']or not result['safety_pass']or not qualified['qualified']:
        raise RuntimeError('Only a finalized, safe, record-qualified unsuccessful window may be attributed')
    from stop_archive import diagnostic_path
    if diagnostic_path(folder).exists()or(OUT/'online_stop.json').exists():
        raise RuntimeError('Facility/safety anomalies require separate full raw review')
    names={1:'VisCDF 看点失准',2:'观察点走不到或被拒绝',3:'安全层限速',4:'监控刹车',5:'规划停滞或活性问题',6:'开机先验不够',7:'其他'}
    if primary not in names or len(explanation.strip())<20:raise RuntimeError('Explicit cause and substantive rationale required')
    if primary==3:raise RuntimeError('Round26 added brake speed layer is disabled; do not invent its events')
    if primary==4 and not(result.get('native_tracking_stops')or result.get('execution_negative_receipts',0)):
        raise RuntimeError('Native monitor cause requires actual native stop/negative evidence; TB monitor is disabled')
    if primary==7:
        others=[p for p in(OUT/'failure_causes').glob('*.json')if p.stem!=tag and json.loads(p.read_text()).get('primary')==7]
        if len(others)>=2:raise RuntimeError('Registered maximum2 other causes already used')
    file=Path(result['raw_run_directory'])/'local_planner_summary.csv'
    text=file.read_text();native=[]
    for r in csv.DictReader(io.StringIO(text)):
        t=int(r['%time'])
        if not result['clock']['arm_clock_ns']<=t<=result['clock']['cutoff_ros_ns']:continue
        payload=','.join([r.get('field.data','')]+r.get(None,[]))
        native.append((t,dict(x.split('=',1)for x in payload.split()if '='in x)))
    if not native:raise RuntimeError('Actual in-window planner evidence missing')
    last=native[-1][1];d4=OUT/'VisCDF_online'/tag/'D4.json'
    cause=dict(tag=tag,checked=True,primary=primary,primary_name=names[primary],explanation=explanation,
        facility_failure=False,valid_result_is_final=True,rerun_forbidden=True,
        evidence=dict(final_fields=last,observation_stall_reason_counts=dict(Counter(r.get('observation_stall_reason','missing')for _,r in native)),
            native_event_counts=dict(Counter(r.get('event','missing')for _,r in native)),
            actual_result={k:result.get(k)for k in('final_distance_cm','near_static_before_success_s','waiting_count','observation_count','observation_arrivals','selected_then_seen_any','selected_then_seen_sensor','execution_negative_receipts')}),
        native_evidence={'local_planner_summary.csv':sha(file)},
        bindings=[dict(file=str(p),sha256=sha(p))for p in(result_path,qual,d4)],
        judgment_scope='Explicit analyst primary-cause judgment from retained real planner/observation records, not a claim of physical impossibility or an automatic post-hoc relabeling.')
    destination=OUT/'failure_causes'/(tag+'.json');immutable(destination,cause)
    from paper_bundle import prepare,replay,retire
    prepare(26,tag);receipt=replay(26,tag);retire(26,tag)
    from compact_private_diagnostics import compact
    compact(26,tag)
    from dedup_static_runtime import dedup
    dedup(26,tag)
    pending=OUT/'pending_attribution'/(tag+'.json')
    if pending.exists():
        target=OUT/'reviewed_attribution'/pending.name;target.parent.mkdir(exist_ok=True)
        if target.exists():raise RuntimeError('Never overwrite a reviewed attribution marker')
        before=sha(pending);pending.rename(target)
        if sha(target)!=before:raise RuntimeError('Informational attribution marker move changed bytes')
    print('Reviewed final unsuccessful result',tag,primary,'paper_MB',receipt['bytes']/1e6,flush=True)


if __name__=='__main__':
    from host_control import paused_GEN
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--primary',type=int,required=True);p.add_argument('--explanation',required=True);a=p.parse_args()
    with paused_GEN('Reviewed failure attribution and sufficient-input replay; between windows only'):
        with allocation('Final unsuccessful-window attribution'):run(a.tag,a.primary,a.explanation)
