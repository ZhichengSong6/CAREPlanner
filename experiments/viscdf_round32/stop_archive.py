"""Resolve byte-identical diagnostic marker moves; safety stops never move."""
from round26_common import *

def diagnostic_path(folder):
    folder=Path(folder);original=folder/'diagnostic_abort.json'
    if original.exists():return original
    receipt=OUT/'ST/marker_moves'/(folder.name+'.json')
    if not receipt.exists():return original
    row=json.loads(receipt.read_text());target=Path(row['archived_path'])
    expected=OUT/'ST/diagnostic_archive'/folder.name/'diagnostic_abort.json'
    if row['original_path']!=str(original)or target!=expected or row['sha256_before']!=row['sha256_after']or sha(target)!=row['sha256_before']:
        raise RuntimeError('Diagnostic archive binding invalid')
    for evidence in [row['independent_review']]+row['isolated_checks']:
        if sha(evidence['file'])!=evidence['sha256']:raise RuntimeError('Diagnostic release evidence changed')
    return target

def archive(folder,evidence,repair_commits,diagnosis,self_checks):
    folder=Path(folder);original=folder/'diagnostic_abort.json'
    if folder.parent!=OUT/'windows':raise RuntimeError('Only this round diagnostic markers may be archived')
    if(OUT/'online_stop.json').exists():raise RuntimeError('A safety stop cannot be cleared by this helper')
    if not original.exists():diagnostic_path(folder);return
    if json.loads(original.read_text()).get('diagnostic_abort')is not True:raise RuntimeError('Not an explicitly diagnostic marker')
    review=json.loads(Path(evidence).read_text())
    if not review.get('safety_conditions_absent_in_observed_interval')or not review.get('producer_proof_complete'):
        raise RuntimeError('Independent safety and emitter proof required')
    if not repair_commits:raise RuntimeError('Committed repair identities required')
    if not diagnosis or not self_checks:raise RuntimeError('Located cause and passing isolated checks required')
    import subprocess
    for commit in repair_commits:subprocess.run(['git','cat-file','-e',commit+'^{commit}'],cwd=WORKTREE,check=True)
    checks=[]
    for check in self_checks:
        value=json.loads(Path(check).read_text())
        if value.get('passed')is not True and value.get('qualified')is not True:raise RuntimeError('Isolated check did not pass')
        digest=sha(check);snapshot=OUT/'ST/evidence'/(digest+'.json')
        if not snapshot.exists():snapshot.parent.mkdir(parents=True,exist_ok=True);snapshot.write_bytes(Path(check).read_bytes())
        if sha(snapshot)!=digest:raise RuntimeError('Immutable check snapshot changed')
        checks.append(dict(file=str(snapshot),sha256=digest,original_file=str(check)))
    target=OUT/'ST/diagnostic_archive'/folder.name/'diagnostic_abort.json'
    if target.exists():raise RuntimeError('Never overwrite an archived stop marker')
    before=sha(original);stamp=original.stat().st_mtime_ns
    review_hash=sha(evidence);review_copy=OUT/'ST/evidence'/(review_hash+'.json')
    if not review_copy.exists():review_copy.write_bytes(Path(evidence).read_bytes())
    if sha(review_copy)!=review_hash:raise RuntimeError('Immutable independent review changed')
    target.parent.mkdir(parents=True,exist_ok=True);os.rename(original,target)
    after=sha(target)
    if before!=after:raise RuntimeError('Archived marker bytes changed')
    ledger=OUT/'windows/starts.jsonl'
    later=[json.loads(l)['tag']for l in ledger.read_text().splitlines()if int(json.loads(l)['wall_ns'])>stamp and json.loads(l)['tag']!=folder.name]if ledger.exists()else[]
    save(OUT/'ST/marker_moves'/(folder.name+'.json'),dict(original_path=str(original),archived_path=str(target),
        original_write_mtime_ns=stamp,moved_wall_ns=time.time_ns(),sha256_before=before,sha256_after=after,
        classification='diagnostic',independent_review=dict(file=str(review_copy),sha256=review_hash,original_file=str(evidence)),repair_commits=repair_commits,
        located_cause=diagnosis,isolated_checks=checks,
        later_starts_before_archive=later,
        scope='Original bytes moved only. No safety marker is deleted, rewritten or moved. Initial two diagnostic archives were completed late; earlier launches remain explicitly disclosed.'))

