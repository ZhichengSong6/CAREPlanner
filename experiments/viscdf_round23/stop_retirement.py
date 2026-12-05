"""Archive ONLY the explicitly reviewed diagnostic; protected612 never moves."""
import argparse
import datetime
import json
import os
import subprocess
import time
from round23_common import ROOT,OUT,STUDY,WORKTREE,sha,save

EXPECTED='946da9b96c1ed375801fa6adab5176aa8b77340c5843713b4aa594a6cc6aa57c'

def inventory():
    paths=[STUDY/'612_round21/online_stop.json']
    paths += [p for p in OUT.glob('*stop*.json') if p.is_file()]
    for folder in (OUT/'windows').glob('*'):
        if folder.is_dir():paths += [p for p in folder.iterdir() if p.is_file() and (p.name=='diagnostic_abort.json' or p.name.endswith('.latch'))]
    rows=[]
    for p in sorted(set(paths)):
        try:body=json.loads(p.read_text())
        except (ValueError,UnicodeError):body=dict(reason='binary latch, requires separate inspection')
        rows.append(dict(path=str(p),written_time=datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(),
            sha256=sha(p),reason=body.get('reason'),classification='safety; user-only release' if p.parent.name=='612_round21' else 'diagnostic' if body.get('diagnostic_abort') else 'safety or unclassified; retained',contents=body))
    fixtures=[p for p in (OUT/'checks').rglob('*.json') if p.name in ('stop.json','diagnostic_abort.json')]
    benches=list((OUT/'S3').rglob('*.latch'))
    result=dict(rows=rows,scope='Current operational round23 markers plus protected612 round21 stop; isolated fixture/bench latches are inventoried separately and never reset',
        isolated_fixture_markers=[dict(path=str(p),sha256=sha(p)) for p in fixtures],
        isolated_bench_latches=[dict(path=str(p),sha256=sha(p)) for p in benches],wall_ns=time.time_ns())
    save(OUT/'ST/inventory.json',result);return result

def retire():
    before=inventory();source=OUT/'online_stop.json'
    if not source.exists():raise RuntimeError('No current marker; never silently perform a different retirement')
    if sha(source)!=EXPECTED:raise RuntimeError('Different safety/stop marker: retained, not authorized for this retirement')
    event=json.loads(source.read_text())
    if event.get('reason')!='external_physics_backlog_over200ms' or event.get('diagnostic_abort') is not True:raise RuntimeError('Not the reviewed diagnostic')
    reviewfile=OUT/'windows/c633lsan002e1retry2/startup_abort_review.json';review=json.loads(reviewfile.read_text())
    launchfile=OUT/'windows/c633lsan002e1retry2/launch_classification.json';launch=json.loads(launchfile.read_text())
    supervisor=json.loads((OUT/'checks/P1_supervisor.json').read_text());guard=json.loads((OUT/'checks/final_arm_guard.json').read_text())
    if sha(WORKTREE/'experiments/viscdf_round23/window_supervisor.py')!=supervisor['supervisor_sha256'] or not supervisor['passed'] or not guard['passed']:raise RuntimeError('Fix/selftest evidence not current')
    if review['retained_stop_sha256']!=EXPECTED or review['d_min_actual_published_UNKNOWN_m']<.005 or review['total_contact_frames'] or launch['planner_motion_commands_after_arm'] or launch['tracker_original_outputs_total'] or launch['negative_decisions']:
        raise RuntimeError('Independent review does not establish zero safety events/original outputs')
    for p in review['producer_files']:
        if sha(p['file'])!=p['sha256']:raise RuntimeError('Raw producer evidence changed')
    for commit in ('6bf0ed5','4e0daf6'):
        subprocess.run(['git','cat-file','-e',commit+'^{commit}'],cwd=WORKTREE,check=True)
    protected=STUDY/'612_round21/online_stop.json';protected_before=sha(protected)
    destination=OUT/'ST/archived/c633lsan002e1retry2/online_stop.original.json';destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():raise RuntimeError('Archive already exists; refuse overwrite')
    receipt=dict(authorization='User round23 continuation2 section1: autonomous diagnostic archive after four evidence conditions; safety markers user-only',
        source=str(source),destination=str(destination),sha256_before=EXPECTED,
        four_conditions=dict(root_cause='Supervisor published ready before draining physics history; documented in retained supervisor_live/heartbeat and original stop. Original code in commit1f95d5c window_supervisor.py readiness block.',
            fix_commits=['6bf0ed5','4e0daf6'],isolated_selftests=dict(supervisor=sha(OUT/'checks/P1_supervisor.json'),final_arm_guard=sha(OUT/'checks/final_arm_guard.json')),
            independent_review=dict(file=str(reviewfile),sha256=sha(reviewfile),d_min_m=review['d_min_actual_published_UNKNOWN_m'],contact_frames=0,original_continuations=0,
                producer_planner_motion_commands_after_arm=launch['planner_motion_commands_after_arm'],producer_brake_commands_after_arm=launch['post_arm_tracker_kinds'].get('2',0),launch_classification_sha256=sha(launchfile))),
        protected612_sha256=protected_before,wall_ns=time.time_ns(),action='atomic rename; original bytes and metadata preserved; no safety stop reset')
    save(OUT/'ST/retirement_intent.json',receipt)
    os.rename(source,destination)
    for directory in (source.parent,destination.parent):
        fd=os.open(str(directory),os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
    receipt['sha256_after']=sha(destination)
    if receipt['sha256_after']!=EXPECTED or sha(protected)!=protected_before:raise RuntimeError('Archive/protected marker identity failure')
    receipt['completed']=True;save(OUT/'ST/retirement.json',receipt);inventory();print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',action='store_true');a=p.parse_args()
    retire() if a.archive else print(json.dumps(inventory(),indent=2))
