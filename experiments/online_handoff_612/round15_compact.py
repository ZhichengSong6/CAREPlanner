"""Remove only byte-verified, archived duplicates created by this round."""
import argparse,hashlib
from pathlib import Path
from zipfile import ZipFile
from run_round8_regression import STUDY,load,save,digest


def stream_hash(stream):
    h=hashlib.sha256()
    for chunk in iter(lambda:stream.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()


def compact(root,tag):
    import os
    if os.getenv('CARE_ALLOW_ARCHIVE_RETENTION')!='true':
        raise RuntimeError('Archive retention is disabled: user requested direct deletion after scoring')
    if not tag.startswith(('c625','c626')):raise ValueError('Only explicitly owned Round15/16 outputs may be compacted')
    round_no=16 if tag.startswith('c626') else 15
    trial=root/'.runtime_tmp'/tag;record=load(trial/'baseline/runs'/(tag+'.json'))
    if record['status']!='COMPLETE' or load(trial/'supervisor.cleanup.json')['remaining']:raise ValueError('Only cleaned, completed trials may be compacted')
    rt=trial/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'));expected=record['result']['archive_sha256']
    if digest(archive)!=expected:raise ValueError('Archive differs from retained source')
    target=next((rt/'outputs/c5_5_vbc_gcdf_regime').glob('*/run/geometry_observations.bag'),None)
    if target is None:return
    if target.is_symlink():raise ValueError('Do not compact a linked historical source')
    with ZipFile(archive) as z:
        member='run/geometry_observations.bag'
        if z.getinfo(member).file_size!=target.stat().st_size:raise ValueError('Duplicate size differs')
        with z.open(member) as f:original=stream_hash(f)
        if digest(target)!=original:raise ValueError('Duplicate bytes differ')
    save(root/STUDY/('612_round'+str(round_no))/'compact'/(tag+'.json'),dict(tag=tag,archive=str(archive),archive_sha256=expected,member=member,
        recoverable_path=str(target),bytes=target.stat().st_size,content_sha256=original,rule='Index written before unlink; restore exactly by extracting this archive member'))
    size=target.stat().st_size;target.unlink();print(tag,'verified archived duplicate freed',size,'bytes',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
    for tag in a.tags:compact(a.workspace,tag)
