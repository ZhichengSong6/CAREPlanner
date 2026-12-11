"""Apply the Round33+ retention floor at the normal paper-pack handoff."""
import re
from pathlib import Path
from common33 import OUT, TMP, read, save, sha


def keep_reasons(result, attribution, qualified, diagnostic):
    reasons=[]
    if diagnostic:
        reasons.append('designated_diagnostic')
    minimum=result.get('d_min_m')
    contacts=result.get('moving_contact_frames')
    continuation=result.get('original_continuations')
    if minimum is None or contacts is None or continuation is None:
        reasons.append('incomplete_safety_fields')
    elif minimum<.010 or contacts>0 or continuation>0:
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


def process(tag, audit, diagnostic=False):
    if not re.fullmatch(r'[A-Za-z0-9_]+',tag):
        raise ValueError('Invalid retained window identity')
    window=OUT/'windows'/tag
    result=read(window/'result.json')
    qualifications=read(window/'record_qualification.json')
    cause=OUT/'failure_causes'/f'{tag}.json'
    reasons=keep_reasons(result,read(cause) if cause.exists() else {},
                         qualifications.get('qualified') is True,diagnostic)
    dest=OUT/'DK/window_retention'/f'{tag}.json'
    if reasons:
        save(dest,dict(tag=tag,kept_originals=True,reasons=reasons))
        return
    audit_sha=verify_audit(audit,tag)
    import paper_bundle
    paper_bundle.OUT,paper_bundle.TMP=OUT,TMP
    TMP.mkdir(parents=True,exist_ok=True)
    core=paper_bundle.prepare(33,tag)
    if core.stat().st_size>50_000_000:
        raise ValueError('Core paper package exceeds 50 MB')
    proof=paper_bundle.replay(33,tag)
    if proof['package_sha256']!=sha(core) or audit_sha!=verify_audit(audit,tag):
        raise RuntimeError('Core or audit changed during qualification')
    save(dest,dict(tag=tag,core_sha256=sha(core),core_bytes=core.stat().st_size,
                 audit_manifest_sha256=audit_sha,status='qualified_for_retirement'))
    paper_bundle.retire(33,tag)
    save(dest,dict(tag=tag,core_sha256=sha(core),core_bytes=core.stat().st_size,
                 audit_manifest_sha256=audit_sha,status='raw_retirement_recorded'))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('audit')
    p.add_argument('--diagnostic', action='store_true')
    a=p.parse_args()
    process(a.tag,a.audit,a.diagnostic)
