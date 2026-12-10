"""Numerically rebuild historical58 with isolated writers, preserving v4.

Original implementations and their original scientific input paths are used.
Every new58 table is compared using its NEW bytes, never by hashing the old
output after a redirected write. No original manifest/SHA sidecar is replaced.
"""
import argparse
import importlib
from common32 import *


class IsolatedWriter:
    def __init__(self, original, destination):
        self.original=Path(original);self.destination=Path(destination)
        self.written={}
    def __call__(self,path,value):
        p=Path(path)
        if not under(p,self.original):
            raise RuntimeError('Unexpected historical writer '+str(p))
        target=self.destination/p.relative_to(self.original)
        save(target,value);self.written[str(p)]=str(target)
    def verify(self,rows):
        checked=[]
        for row in rows:
            path=self.written.get(row['file'])
            if path is None:raise RuntimeError('Expected table was not regenerated '+row['name'])
            actual=sha(path)
            if actual!=row['sha256']:
                raise RuntimeError('New numerical table differs '+row['name'])
            checked.append(dict(name=row['name'],file=path,sha256=actual,
                                expected=row['sha256'],equal=True))
        return checked


def verify_inputs(manifest):
    for row in manifest['inputs']+manifest['outputs']:
        if not Path(row['file']).is_file() or sha(row['file'])!=row['sha256']:
            raise RuntimeError('Protected v4 file mismatch '+row['file'])


def run(label):
    # Historical recomputation uses original implementations and paths, even
    # though the current round also reuses helpers with the same module names.
    if 'paths_config31' in sys.modules:
        if sys.modules['paths_config31'].OUT != R31:
            raise RuntimeError('Historical replay requires a fresh original-path process')
    sys.path.insert(0, str(PARENT_CODE))
    base=OUT/'DK/paper_rechecks'/label
    if (base/'completed.json').exists():raise RuntimeError('Completed recheck is immutable')
    parent=R31/'PKG/v4/manifest.json';parent_hash=sha(parent)
    assert parent_hash==json.loads((OUT/'DR/authority.json').read_text())['parent_manifest_sha256']
    reference=json.loads(parent.read_text());verify_inputs(reference)
    started=time.time_ns();base.mkdir(parents=True,exist_ok=True)
    import rebuild36_31,recheck_v2_30
    old=(rebuild36_31.OUT,rebuild36_31.DEST,recheck_v2_30.OUT)
    legacy_root=base/'legacy_numeric'
    try:
        rebuild36_31.OUT=legacy_root
        rebuild36_31.DEST=legacy_root/'PKG/recomputed_legacy36'
        recheck_v2_30.OUT=legacy_root
        rebuild36_31.run()
    finally:
        rebuild36_31.OUT,rebuild36_31.DEST,recheck_v2_30.OUT=old
    legacy=legacy_root/'PKG/recomputed_legacy36/manifest.json'
    assert json.loads(legacy.read_text())['qualified']
    writer=IsolatedWriter(R31,base/'fresh31')
    modules=[importlib.import_module(name)for name in
             ['package31','report_facts31','devb_summary31','draft31']]
    originals=[m.save for m in modules]
    try:
        for module in modules:module.save=writer
        # The36 have just independently been numerically rebuilt above. This
        # invocation reads the equal historical36, then regenerates all58 into
        # the isolated writer. The parent's files and timing records stay put.
        modules[0].run(rebuild=False,final=True)
    finally:
        for module,original in zip(modules,originals):module.save=original
    checked=writer.verify(reference['outputs'])
    # Also test newly produced scientific helper records, which the original
    # package may read back at historical paths after generating them.
    helper_names=['P6/formal_facts.json','F1/acceptance.json','F1prime/acceptance.json',
                  'DEVB/evaluation_manifest.json','DEVB/closed_summary.json',
                  'P9/test_amendment_draft.json']
    for name in helper_names:
        assert sha(base/'fresh31'/name)==sha(R31/name),'Derived helper differs '+name
    verify_inputs(reference)
    assert sha(parent)==parent_hash
    save(base/'completed.json',dict(qualified=True,label=label,
         began_wall_ns=started,ended_wall_ns=time.time_ns(),
         parent_manifest_sha256=parent_hash,legacy36_numeric_recomputed=True,
         legacy_numeric_manifest=str(legacy),legacy_numeric_manifest_sha256=sha(legacy),
         original58_recomputed_equal=len(checked),rows=checked,
         protected5944_inputs_unchanged=True,original_manifest_and_sidecars_untouched=True,
         new_bytes_compared_not_old_output_hashes=True,source_sha256=sha(__file__)))
    print('ROUND32_ORIGINAL58_RECOMPUTE_PASS',len(checked),sha(base/'completed.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label');a=p.parse_args();run(a.label)
