"""Retain complete observation/route decision streams with each native minimum set."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
from round19_protocol import stage
from run_round8_regression import load,save,digest

def augment(root,tag):
    out=stage(root);dest=out/'retained'/tag;manifest=load(dest/'manifest.json');archive=dest/'minimal_raw.zip'
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';folder=rt/'outputs/cdf_model_ab'
    rows=[]
    with ZipFile(archive,'a',ZIP_DEFLATED,compresslevel=6) as z:
        names=set(z.namelist())
        for file in sorted(folder.glob(tag+'*.jsonl')):
            name='decision_raw/'+file.name;sha=digest(file)
            if name in names:
                if hashlib.sha256(z.read(name)).hexdigest()!=sha:raise ValueError('Window decision stream changed after retention')
            else:z.write(file,name)
            rows.append(dict(member=name,source=str(file),bytes=file.stat().st_size,sha256=sha))
    manifest.update(minimal_raw_zip_sha256=digest(archive),minimal_raw_zip_bytes=archive.stat().st_size,
                    decision_streams=rows,all_observation_route_jsonl_retained=True)
    manifest['minimal_raw_total_bytes']=manifest['native_raw_zip_bytes']+manifest['minimal_raw_zip_bytes']
    save(dest/'manifest.json',manifest);return manifest
