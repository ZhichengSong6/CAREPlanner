"""Source + identity-bound historical liveness diagnosis; no policy edits."""
import collections
from core_evidence30 import *
FROZEN=ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree'
def old_messages(z,name,lo,hi):
    rows=[]
    for r in csv.DictReader(io.StringIO(z.read(name).decode())):
        t=int(r['%time'])
        if lo<=t<=hi:
            text=','.join([r.get('field.data','')]+r.get(None,[]));rows.append((t,dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)',text)),text))
    return rows
def run():
    planner=FROZEN/'src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp';continuity=FROZEN/'src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py';acquisition=FROZEN/'src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py';vbc=FROZEN/'src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp'
    c=Core('c639g19026e1');r=c.json('window/result.json');lo=r['clock']['arm_clock_ns'];hi=lo+60_000_000_000;events=c.messages('native/local_planner_summary.csv',lo,hi)
    holds=[dict(sim_s=(t-lo)*1e-9,fields=f)for t,f,_ in events if f.get('event')=='primitive_observation_start_blocked_hold']
    vbc_receipts=[f for _,f,_ in c.messages('native/candidate_admission_status.csv',lo,hi)if f.get('admission_stage')=='terminal'and f.get('safety_gate')=='vbc'and f.get('result')=='unsafe']
    evidence=json.loads(vbc_receipts[0]['vbc_evidence'])if len(vbc_receipts)==1 else None
    scene19=dict(tag=c.tag,minimum_distance_mm=r['d_min_m']*1000,native_start_holds=holds,native_VBC_witness=evidence,conclusion='起点20mm门槛锁住有直接证据，但本窗原生起点距离约9.799mm，已低于执行10mm；不能把它当作单纯10–20mm死结，也不能据此放行起点豁免。',exact20mm_band_example=False,core_sha256=sha(c.path));c.close()
    old=STUDY/'viscdf_round26/paper_windows/round26/c636fl015n2.zip'
    with zipfile.ZipFile(old)as z:
        result=json.loads(z.read('window/result.json'));begin=result['clock']['arm_clock_ns'];ev=old_messages(z,'native/local_planner_summary.csv',begin,begin+60_000_000_000)
        counts=collections.Counter(f.get('event')for _,f,_ in ev);h=[dict(sim_s=(t-begin)*1e-9,fields=f)for t,f,_ in ev if'hold'in f.get('event','')]
        old_row=dict(tag='c636fl015n2',minimum_distance_mm=result['d_min_m']*1000,native_start_blocked_count=counts.get('primitive_observation_start_blocked_hold',0),replacement_exhausted_holds=counts.get('repair_candidate_replacement_exhausted_hold',0),last_hold=h[-1]if h else None,conclusion='未证明为20mm起点死结：实测17.873mm只是全窗最小值；原生末次保持原因是替换额度耗尽，未出现primitive_observation_start_blocked_hold。优先证据指向恢复活性。',core_sha256=sha(old))
    d3=dict(code_conclusion='Frozen guard explicitly includes timestep0 and rejects start_distance<=20mm when initial_shell_recovery is disabled. Candidate VBC also includes the initial frame. This is an actual fixed-start restriction, not only a terminal-path margin.',evidence=[source_lines(planner,6081,6121),source_lines(planner,350,360),source_lines(vbc,2425,2433),source_lines(planner,3560,3612)],scene19=scene19,old_F0L=old_row,modification_authorized_now=False,P0_stop_retained=True)
    save(OUT/'P1/D3/summary.json',d3)
    c=Core('c639g26028e1');r=c.json('window/result.json');lo=r['clock']['arm_clock_ns'];hi=lo+60_000_000_000;native=c.messages('native/local_planner_summary.csv',lo,hi);term=c.messages('native/candidate_admission_status.csv',lo,hi);terminal=[f for _,f,_ in term if f.get('admission_stage')=='terminal'];reject=[f for f in terminal if f.get('result')=='unsafe'];counts=collections.Counter(f.get('event')for _,f,_ in native)
    d4=dict(tag=c.tag,scene=26,observation_count=r['observation_count'],selection_queries=r['selection_VisCDF_queries'],guidance_queries=r['guidance_VisCDF_queries'],terminal_rejected_gates=dict(collections.Counter(f.get('safety_gate')for f in reject)),native_events=dict(counts),conclusion='Repeated known-occupied final geometry failures do not create UNKNOWN observation obligations. The frozen extractor explicitly ignores occupied rows. This window repeatedly solved/published goal candidates, rather than entering an UNKNOWN-driven acquisition episode; no evidence supports a VisCDF inference failure.',triggers=[dict(cause='UNKNOWN VBC earliest blocker/coherent obligation',view_search=True),dict(cause='Final GCDF unsafe UNKNOWN rows with matching rejected executable',view_search=True),dict(cause='Repeated no-progress in existing observation with valid token/obligation and remaining replacement budget',view_search=True),dict(cause='Known occupied-only GCDF geometry failure',view_search=False),dict(cause='Known collision without a constructed UNKNOWN detour obligation',view_search=False),dict(cause='Fixed-start20mm refusal or replacement exhausted without new obligation',view_search=False)],evidence=[source_lines(continuity,2711,2740),source_lines(continuity,2938,2963),source_lines(acquisition,901,953),source_lines(planner,3706,3739)],core_sha256=sha(c.path),causality_scope='Code mechanism + actual per-window gate/trigger counts; no unrecorded internal callback order inferred.')
    save(OUT/'P1/D4/summary.json',d4);c.close();print('D3_D4_COMPLETE',flush=True)
if __name__=='__main__':run()
