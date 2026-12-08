"""Retained-window EtP eligibility, including preregistered timeout fairness."""
import numpy as np
from round26_common import *
from etp_metrics29 import run as metrics,read,distribution

def run():
    rows=[];all_admissions=[];failures=[]
    for p in sorted((OUT/'windows').glob('c639eg*/result.json')):
        tag=p.parent.name;r=json.loads(p.read_text());q=json.loads(read(tag,'record_qualification.json'));eq=json.loads(read(tag,'EtP_record_qualification.json'));m=metrics(tag)
        all_admissions+=m['admissions'];valid=r['valid']and q['qualified']and eq['qualified']
        if not valid:failures.append(tag)
        d4=json.loads((OUT/'VisCDF_online'/tag/'D4.json').read_text())
        totals={};rates={}
        for kind in('any_sensor','selected_sensor'):
            values=[v for row in d4['rows']for v in(row['selected_then_seen_3s'][kind]or[])]
            hits=sum(v is True for v in values);den=sum(v is not None for v in values)
            totals[kind]=dict(hits=hits,observable=den,censored=sum(v is None for v in values));rates[kind]=hits/den if den else None
        row=dict(tag=tag,scene=r['generated_scene_index'],case=r['case'],category=r['generated_category'],valid=valid,reached=r['reached'],arrival_sim_s=r['arrival_sim_s'],final_distance_cm=r['final_distance_cm'],d_min_mm=r['d_min_m']*1000,contacts=r['moving_contact_frames'],continuations=r['original_continuations'],RTF_min=r['RTF_min'],RTF_median=r['RTF_median'],background_compute=r['background_compute_present'],full_exploration=m['full_exploration_count'],exploration_required=eq['exploration_required'],admissions=m['completed_admissions'],timeouts=m['timeout_count'],signed_receipt_delay=m['signed_receipt_delay'],segments=m['segments'],decision_wall=m['full_exploration_decision_wall'],seen_3s=totals,seen_3s_rate=rates,wall=json.loads((p.parent/'wall29.json').read_text())if(p.parent/'wall29.json').exists()else None,source_result_sha256=sha(p))
        cause=OUT/'failure_causes'/(tag+'.json')
        if cause.exists():row['attribution']=json.loads(cause.read_text())
        rows.append(row)
    timeouts=sum(a['timeout']for a in all_admissions);fraction=timeouts/len(all_admissions)if all_admissions else None;delay=distribution([a['submit_to_receipt_s']for a in all_admissions if a['paired_signed']]);fairness_bad=bool(fraction is not None and fraction>.1 and delay['p99_s']is not None and delay['p99_s']>.5)
    rehearsal=json.loads((OUT/'qualification/RH_EtP.json').read_text());blocked_ok=all(not r['exploration_required']or r['full_exploration']>0 for r in rows)
    eligible=rehearsal['qualified']and len(rows)==10 and sum(r['valid']for r in rows)>=9 and blocked_ok and not fairness_bad
    output=dict(rows=rows,completed=len(rows),valid=sum(r['valid']for r in rows),reached=sum(r['reached']for r in rows),timeouts=timeouts,admissions=len(all_admissions),timeout_fraction=fraction,signed_receipt_delay=delay,timeout_fairness_pass=not fairness_bad,blocked_windows_have_complete_decision=blocked_ok,rehearsal_pass=rehearsal['qualified'],qualified=eligible,invalid_windows=failures,safety=dict(d_min_mm=min((r['d_min_mm']for r in rows),default=None),contacts=sum(r['contacts']for r in rows),continuations=sum(r['continuations']for r in rows)),scope='Dev-only fairness pool; rehearsal excluded. Exact accepted submission-to-completion pairing includes callback scheduling. Boundary unfinished operations are censored, not counted as timeouts; original count preserved separately in each record qualification.')
    save(OUT/'P2/EtP_summary.json',output)
    save(OUT/'DR/EtP_actual_timeout_fairness.json',dict(admissions=len(all_admissions),timeouts=timeouts,timeout_fraction=fraction,signed_receipt_delay=delay,criterion='Ineligible only if timeout fraction>10% AND signed receipt delay p99>.5s',wait_limit_s=1.,wait_limit_changed=False,qualified=eligible))
    print('ETP_SUMMARY',len(rows),'valid',output['valid'],'reached',output['reached'],'eligible',eligible,flush=True)
    return output
if __name__=='__main__':run()
