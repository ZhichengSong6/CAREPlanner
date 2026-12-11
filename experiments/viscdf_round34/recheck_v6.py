"""Reassemble v6 from retained inputs without replaying the sealed test set."""
from pathlib import Path
import time

from common34 import OUT, V6, read, save, sha
import package_v6


def run(label):
    base = OUT / 'DK/recheck' / label
    original = read(V6)
    for key, value in original['inputs'].items():
        if sha(Path(key)) != value:
            raise RuntimeError('Frozen v6 input changed: '+key)
    package_v6.PACKAGE = base / 'tables'
    package_v6.run()
    new = read(package_v6.PACKAGE / 'manifest.json')
    expected = {r['name']: r for r in original['tables']}
    actual = {r['name']: r for r in new['tables']}
    rows = []
    for name, prior in expected.items():
        row = actual.get(name)
        same = row is not None and sha(Path(row['file'])) == prior['sha256'] == sha(Path(prior['file']))
        rows.append(dict(name=name, sha256=prior['sha256'], equal=same))
    count = sum(r['equal'] for r in rows)
    receipt = dict(tables=rows, count=count, qualified=count==82 and set(actual)==set(expected),
                   original_v6_sha256=sha(V6), wall_ns=time.time_ns(), sealed_test_geometry_read=False)
    save(base / 'completed.json',receipt)
    if not receipt['qualified']:
        raise RuntimeError('Round33 v6 assembly mismatch')
    print('R34_REBUILD_V6',label,count,flush=True)


if __name__=='__main__':
    import sys
    run(sys.argv[1])
