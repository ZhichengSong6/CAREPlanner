"""Append additional native inputs without removing any unique source data."""
import argparse,os,shutil
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from run_round8_regression import load,save
from round17_protocol import stage,sha


def run(root):
    for manifest in sorted((stage(root)/'retained').glob('*/manifest.json')):
        dest=manifest.parent;tag=dest.name;archive=dest/'minimal_raw.zip';m=load(manifest)
        if sha(archive)!=m['minimal_raw_zip_sha256']:raise ValueError('Existing minimal archive changed')
        rt=root/'.runtime_tmp'/tag
        wanted=[(p,'native_map_query_receipts/'+p.name) for p in sorted((rt/'receipts').glob('map*.jsonl'))]
        wanted += [(p,'native_qp/'+p.name) for p in sorted((rt/'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime').glob('*/qp_*.json'))]
        wanted += [(p,p.name) for p in (dest/'audit_revision_joins.json',dest/'audit_revision_deltas.npz') if p.exists()]
        with ZipFile(archive) as z:
            names=set(z.namelist());wanted=[(p,n) for p,n in wanted if n not in names]
        if not wanted:continue
        tmp=archive.with_suffix('.extra.tmp');shutil.copyfile(archive,tmp)
        with ZipFile(tmp,'a',compression=ZIP_DEFLATED,compresslevel=6) as z:
            for p,n in wanted:z.write(p,n)
        with ZipFile(tmp) as z:
            if z.testzip() is not None:raise ValueError('Augmented archive CRC mismatch')
            for p,n in wanted:
                import hashlib
                if hashlib.sha256(z.read(n)).hexdigest()!=sha(p):raise ValueError('Additional input differs')
        os.replace(tmp,archive)
        m.update(minimal_raw_zip_sha256=sha(archive),minimal_raw_zip_bytes=archive.stat().st_size,
            extra_native_inputs=[dict(member=n,sha256=sha(p),bytes=p.stat().st_size) for p,n in wanted])
        m['minimal_raw_total_bytes']=m.get('native_raw_zip_bytes',0)+m['minimal_raw_zip_bytes']
        save(manifest,m);print(tag,'additional files',len(wanted),'minimal bytes',m['minimal_raw_zip_bytes'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
