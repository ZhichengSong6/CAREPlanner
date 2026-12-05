"""One completed task's evidence; never launches or repeats a task."""
import json
from round24_common import OUT,OLD,WINDOWS,save,sha
from exclusive_compute import allocation

def run(tag):
    folder=OUT/'windows'/tag
    with allocation('offline window review'):
        from window_score import score
        from online_viscdf_audit import run as optical
        from rehearsal_qualification import map_receipts
        from window_storage import maintain
        score(tag);optical(tag);joined=map_receipts(tag)
        result=json.loads((folder/'result.json').read_text())
        d4=json.loads((OUT/'VisCDF_online'/tag/'D4.json').read_text())
        result.update(observation_count=d4['selections'],observation_arrivals=d4['arrivals'],
            observation_hits=sum(r.get('pose_hit') is True for r in d4['rows']),
            map_receipts_pass=joined['passed'],D4_all_arrivals_complete=d4['all_arrivals_have_O2_O3_O4'])
        save(folder/'result.json',result)
        # All raw payloads survive in verified lossless containers/ZIPs.
        maintain(tag)
        prepared=json.loads((folder/'prepared.json').read_text());index=prepared['index']
        if index in (0,1):
            oldtag=WINDOWS[0 if index==0 else 5]
            previous=json.loads((OLD/'windows'/oldtag/'result.json').read_text())
            qualified=result['safety_pass'] and result['valid'] and joined['passed'] and d4['all_arrivals_have_O2_O3_O4'] and result['reached']
            save(OUT/'windows'/('SAN_qualified_'+str(index)+'.json'),dict(qualified=qualified,
                tag=tag,previous_tag=oldtag,F0_reached=previous['reached'],F0L_reached=result['reached'],
                F0_time_s=previous['arrival_sim_s'],F0L_time_s=result['arrival_sim_s'],
                result_sha256=sha(folder/'result.json'),claim='Sanity outcomes only; no historical callback-order replay claimed'))
        print(tag,'finalized',result['reached'],result['arrival_sim_s'],'safe',result['safety_pass'],
            'D4',d4['arrivals'],'hits',result['observation_hits'],flush=True)
        if not result['valid'] or not result['safety_pass'] or (OUT/'online_stop.json').exists():
            raise RuntimeError('Task validity/safety blocks further starts')
        if not joined['passed'] or not d4['all_arrivals_have_O2_O3_O4']:
            raise RuntimeError('Record completeness needs diagnosis before next task')
        if index in (0,1) and not qualified:raise RuntimeError('SAN did not reproduce arrival; diagnose before HO')
    return result

if __name__=='__main__':
    import sys
    # Offline-only retained numerical map readers.
    from round24_common import ROOT
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    run(sys.argv[1])
