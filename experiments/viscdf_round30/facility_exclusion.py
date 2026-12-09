"""One evidence-bound facility replacement; never discard a valid outcome."""
from round26_common import *

TAG='c636ra002e2retry1'
REPLACEMENT='c636ra002e2retry2'

def excluded(folder):
    receipt=OUT/'facility_failures'/('replacement_'+folder.name+'.json')
    if not receipt.exists():return False
    data=json.loads(receipt.read_text())
    if folder.name!=TAG or data.get('replacement_tag')!=REPLACEMENT:
        raise RuntimeError('Unregistered facility exclusion')
    if data.get('formal_start_still_charged')is not True or data.get('replacement_limit')!=1:
        raise RuntimeError('Facility accounting must remain charged')
    for row in data['evidence']:
        actual=Path(row['file'])
        if not actual.exists()and actual==folder/'diagnostic_abort.json':
            from stop_archive import diagnostic_path
            actual=diagnostic_path(folder)
        if sha(actual)!=row['sha256']:raise RuntimeError('Facility review evidence changed')
    review=json.loads((folder/'partial_review.json').read_text())
    classification=json.loads((folder/'launch_classification.json').read_text())
    from stop_archive import diagnostic_path
    diagnostic=json.loads(diagnostic_path(folder).read_text())
    if (folder/'result.json').exists()or review['valid60s']or not review['facility_abort']:
        raise RuntimeError('A valid finalized outcome cannot be excluded')
    if not review['safety_conditions_absent_in_observed_interval']or not review['producer_proof_complete']:
        raise RuntimeError('Independent safety/emitter proof is required')
    if classification['category']!='formal' or diagnostic['reason']!='external_physics_backlog_over200ms':
        raise RuntimeError('Unexpected facility abort')
    return True

def register():
    folder=OUT/'windows'/TAG
    if(OUT/'online_stop.json').exists():raise RuntimeError('Safety stop retained')
    check=OUT/'checks/vector_supervisor.json'
    result=json.loads(check.read_text())
    if not result['passed']or result['source_sha256']!=sha(WORKTREE/'experiments/viscdf_round30/vector_command_history.py'):
        raise RuntimeError('Passing repair check is stale')
    # No native guard/controller/planner change. The archived early abort is
    # outside the planner and cannot be assigned a60s nonarrival outcome.
    files=[folder/name for name in('partial_review.json','diagnostic_abort.json','launch_classification.json')]+[check]
    import subprocess
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip()
    receipt=OUT/'facility_failures'/('replacement_'+TAG+'.json')
    if receipt.exists():
        excluded(folder);return
    save(receipt,dict(original_tag=TAG,replacement_tag=REPLACEMENT,replacement_limit=1,
        authority='Inherited continuation2 startup rule: one evidence-proven post-arm facility replacement, both attempts reported. Round26 forbids rerunning valid unsuccessful windows; this interval was aborted before60s and never finalized.',
        formal_start_still_charged=True,full_raw_retained=True,repair_commit=commit,
        repair_scope='Passive publication-history vectorization;3,000 interval fixtures and actual-record replay pass. Online backlog improvement remains to be tested; native guard deadlines unchanged.',
        evidence=[dict(file=str(p),sha256=sha(p))for p in files]))
    excluded(folder)

if __name__=='__main__':register()
