"""Regenerate all 66 historical tables through their original code in isolation."""
import sys
import time
from pathlib import Path

from common33 import OUT, R32, read, save, sha
import package32
from paper_recheck32 import verify_inputs


def run(label):
    branch_proof = OUT/'DK/recheck'/label
    manifest_path = R32/'PKG/v5/manifest.json'
    manifest = read(manifest_path)
    original = sha(manifest_path)
    verify_inputs(manifest)
    wrote = {}
    allowed = [R32/'PKG/v5', R32/'P5/test_amendment_draft.json']

    def redirect(path, value):
        path = Path(path)
        if not any(path == p or p in path.parents for p in allowed):
            raise RuntimeError('Unexpected historical output path')
        destination = branch_proof/'tables'/path.relative_to(R32)
        save(destination, value)
        wrote[str(path)] = destination

    package32.save = redirect
    package32.run()
    result=[]
    for row in manifest['outputs']:
        produced = wrote.get(row['file'])
        same = produced is not None and sha(produced)==row['sha256']
        result.append(dict(name=row['name'],equal=same,
                           expected=row['sha256'],actual=sha(produced) if produced else None))
    verify_inputs(manifest)
    if sha(manifest_path)!=original:
        raise RuntimeError('Historical v5 manifest changed')
    matched=sum(r['equal'] for r in result)
    save(branch_proof/'completed.json',dict(qualified=matched==66, equal=matched,
        expected=66, rows=result, original_manifest_sha256=original,ended_ns=time.time_ns()))
    print('ROUND33_V5_RECHECK',label,matched,'/66',flush=True)
    if matched!=66:
        raise RuntimeError('New isolated replay differs from registered v5 tables')


if __name__=='__main__':
    run(sys.argv[1])
