"""Apply the Round33+ retention floor at the normal paper-pack handoff."""
import re
import shutil
from pathlib import Path
from common33 import OUT, ROOT, TMP, read, save, sha


def keep_reasons(result, attribution, qualified, diagnostic):
    reasons=[]
    if diagnostic:
        reasons.append('designated_diagnostic')
    minimum=result.get('d_min_m')
    contacts=result.get('moving_contact_frames')
    continuation=result.get('original_continuations')
    absent_unknown = minimum is None and result.get('unknown_evidence_empty') is True
    if (minimum is None and not absent_unknown) or contacts is None or continuation is None:
        reasons.append('incomplete_safety_fields')
    elif (not absent_unknown and minimum<.010) or contacts>0 or continuation>0:
        reasons.append('near_safety_or_stop_event')
    if not qualified or not result.get('valid') or not result.get('safety_pass'):
        reasons.append('unqualified_recording_or_window')
    if not result.get('reached') and (
        attribution.get('checked') is not True or attribution.get('facility_failure') is not False
    ):
        reasons.append('unresolved_failure')
    return reasons


def verify_audit(index, tag):
    """Trace-derived path and SHA receipts must bind every retained audit payload."""
    index=Path(index)
    root=(OUT/'decision_audit'/tag).resolve()
    if root not in index.resolve().parents:
        raise ValueError('The retained audit must be outside all raw window directories')
    data=read(index)
    if data.get('qualified') is not True or not data.get('files'):
        raise ValueError('Audit manifest unqualified or empty')
    for row in data['files']:
        path=Path(row['file'])
        if not path.is_absolute() or root not in path.resolve().parents or sha(path)!=row['sha256']:
            raise ValueError('Audit file missing, out of scope or changed')
    return sha(index)


def process(tag, audit, diagnostic=False, *, round_number=33, retire_private=False):
    if not re.fullmatch(r'[A-Za-z0-9_]+',tag):
        raise ValueError('Invalid retained window identity')
    window=OUT/'windows'/tag
    result=read(window/'result.json')
    qualifications=read(window/'record_qualification.json')
    cause=OUT/'failure_causes'/f'{tag}.json'
    reasons=keep_reasons(result,read(cause) if cause.exists() else {},
                         qualifications.get('qualified') is True,diagnostic)
    dest=OUT/'DK/window_retention'/f'{tag}.json'
    if reasons and (not retire_private or not qualifications.get('qualified') or
                    not result.get('valid') or not result.get('safety_pass')):
        save(dest,dict(tag=tag,kept_originals=True,reasons=reasons))
        return
    audit_sha=verify_audit(audit,tag)
    import paper_bundle
    paper_bundle.OUT,paper_bundle.TMP=OUT,TMP
    TMP.mkdir(parents=True,exist_ok=True)
    core=paper_bundle.prepare(round_number,tag)
    if core.stat().st_size>50_000_000:
        raise ValueError('Core paper package exceeds 50 MB')
    proof=paper_bundle.replay(round_number,tag)
    if proof['package_sha256']!=sha(core) or audit_sha!=verify_audit(audit,tag):
        raise RuntimeError('Core or audit changed during qualification')
    if reasons:
        save(dest,dict(tag=tag,kept_originals=True,reasons=reasons,core_sha256=sha(core),
                       core_bytes=core.stat().st_size,audit_manifest_sha256=audit_sha))
        return
    save(dest,dict(tag=tag,core_sha256=sha(core),core_bytes=core.stat().st_size,
                 audit_manifest_sha256=audit_sha,status='qualified_for_retirement'))
    private = None
    private_allocated = None
    if retire_private:
        record=read(window/'prepared.json')
        private=ROOT/'.runtime_tmp'/tag
        if (not tag.startswith('c642r34') or Path(record['folder'])!=private or
                private.is_symlink() or not shutil.rmtree.avoids_symlink_attacks):
            raise RuntimeError('Private runtime scope is not safe for retirement')
        census=read(window/'host_census_ended.json')
        native=read(private/'baseline/runs'/f'{tag}.json')
        if (not census.get('ended') or native.get('status')!='COMPLETE' or
                native['result']['cleanup']['remaining']):
            raise RuntimeError('Private runtime process shutdown is unverified')
        import subprocess
        private_allocated=int(subprocess.check_output(['du','-sx','-B1',str(private)],text=True).split()[0])
        save(dest,dict(tag=tag,core_sha256=sha(core),core_bytes=core.stat().st_size,
                      audit_manifest_sha256=audit_sha, private=str(private),
                      private_allocated_bytes=private_allocated,status='retirement_intent'))
    paper_bundle.retire(round_number,tag)
    if private is not None:
        shutil.rmtree(private)
    save(dest,dict(tag=tag,core_sha256=sha(core),core_bytes=core.stat().st_size,
                 audit_manifest_sha256=audit_sha,private_directory_removed=private is not None,
                 private_allocated_bytes=private_allocated,status='raw_retirement_recorded'))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('audit')
    p.add_argument('--diagnostic', action='store_true')
    a=p.parse_args()
    process(a.tag,a.audit,a.diagnostic)
