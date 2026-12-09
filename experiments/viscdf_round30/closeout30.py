"""Evidence-only closeout after all owned research workers have exited."""
import datetime
from common30 import *
def run():
    d1=json.loads((OUT/'P1/D1/certificate_reuse/test_counts.json').read_text());dev=json.loads((OUT/'P1/D1/certificate_reuse/development.json').read_text())['rows'];pkg=json.loads((OUT/'PKG/v3/manifest.json').read_text())
    assert len(dev)==10 and sum(sum(v.values())for v in d1['counts'].values())==29
    for r in pkg['inputs']+pkg['outputs']:
        if sha(r['file'])!=r['sha256']:raise RuntimeError('v3 retained input/output changed '+r['file'])
    from cleanup30 import verify
    verify()
    review=json.loads((OUT/'DA/runtime_review.json').read_text());assert review['qualified']and not review['unclassified']
    for r in review['rows']:
        if sha(Path(__file__).parent/r['file'])!=r['sha256']:raise RuntimeError('Auxiliary source changed after final audit')
    begin=json.loads((OUT/'bootstrap30.json').read_text())['wall_ns'];end=time.time_ns();samples=[];previous=None;gaps=[]
    log=STUDY/'viscdf_round23/disk_v2/every_2s.jsonl'
    # Only this round's samples, never the historical all-round peak94.5GB.
    with log.open()as f:
        for line in f:
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            wall=r.get('wall_ns',0)
            if wall<begin:previous=r;continue
            if wall>end:break
            if previous is not None:gaps.append((wall-previous['wall_ns'])/1e9)
            samples.append(r);previous=r
    if not samples:raise RuntimeError('Round30 disk timeline missing')
    sample_file=OUT/'DK/round30_monitor_samples.jsonl';sample_file.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n'for r in samples))
    live=json.loads((STUDY/'viscdf_round23/disk_v2/live.json').read_text());peak=max(r['project_upper_bytes']for r in samples if r.get('project_upper_bytes')is not None)
    status=dict(begin_wall_ns=begin,end_wall_ns=end,elapsed_s=(end-begin)*1e-9,formal=0,formal_cap=70,nonformal=0,nonformal_cap=25,actual_deployment_smokes=0,new_simulator_or_planner_runs=0,P0_stop_sha256=sha(OUT/'P0/line_stop.json'),P0_stop_not_cleared=True,all_general_cleanup_closed=True,offline_D1_scenes=39,development_geometry_scenes=10,test_geometry_only_sealed_scenes=29,source_only_F1_not_built=True,git_branch='research/viscdf-paper-round30',current_project_bytes=live['project_bytes'],round_peak_upper_bytes=peak,monitor_wall_gap_max_s=max(gaps),recorded_monitor_gap_max_s=max(r.get('record_gap_s',0)for r in samples),monitor_timeline_sha256=sha(sample_file),heartbeat_4s_requirement_passed=max(gaps)<=4.,v3_sha256=sha(OUT/'PKG/v3/manifest.json'),test_amendment_sha256=sha(OUT/'P7/test_amendment_draft.json'),test_amendment_not_effective=True,test_windows_run=0)
    save(OUT/'DR/final_closeout.json',status);print('ROUND30_OFFLINE_CLOSEOUT',json.dumps(status),flush=True)
if __name__=='__main__':run()
