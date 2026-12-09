"""Enroll proven Round29 helpers into an independent Round30 namespace."""
import shutil
from common30 import *
def run():
    source=WORKTREE/'experiments/viscdf_round29';dest=Path(__file__).parent;records=[]
    for p in source.rglob('*'):
        if not p.is_file()or '__pycache__'in p.parts or p.suffix not in('.py','.sh','.cpp'):continue
        q=dest/p.relative_to(source)
        if q.exists():raise RuntimeError('Never overwrite enrolled helper '+str(q))
        text=p.read_text().replace('viscdf_round29','viscdf_round31')
        q.parent.mkdir(parents=True,exist_ok=True);q.write_text(text);q.chmod(p.stat().st_mode)
        records.append(dict(source=str(p),destination=str(q),parent_sha256=sha(p),namespace_sha256=sha(q)))
    common=dest/'round26_common.py';text=common.read_text().replace("R28 = STUDY/'viscdf_round28'","R28 = STUDY/'viscdf_round28'\nR29 = STUDY/'viscdf_round29'");common.write_text(text)
    pairs=['c','controller','build','runtime_inputs','revision_C']
    for name in pairs:
        for p in(R29/name).glob('*.json'):
            q=OUT/name/p.name;q.parent.mkdir(parents=True,exist_ok=True)
            if q.exists():raise RuntimeError('Output enrollment would overwrite '+str(q))
            shutil.copyfile(p,q)
            assert sha(p)==sha(q)
    for name in ['GEN/final_manifest.json','ETP/active_build.json']:
        p=R29/name;q=OUT/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q);assert sha(p)==sha(q)
    for name in ['test_order.json','analysis_contract.json','status.json','decision_export_addendum.json']:
        p=R29/'PREREG'/name;q=OUT/'PREREG'/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q);assert sha(p)==sha(q)
    save(OUT/'bootstrap30.json',dict(wall_ns=time.time_ns(),records=records,scope='Copied proven helper code; namespace changes only at enrollment, subsequent differences independently audited. Inherited preregistration archived, never executable tests in Round30.'))
    print('ENROLLED',len(records),flush=True)
if __name__=='__main__':run()
