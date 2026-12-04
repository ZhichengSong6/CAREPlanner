"""Verify/recompute inference with the actual ncdf_l4c CPU deployment build."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
from common import ROOT,OUT,SWITCHES,sha,save
from a1_evaluate import models,tables,timing


def run(bench=False):
    for flag in SWITCHES:os.environ[flag]='false'
    torch.set_num_threads(2);torch.set_num_interop_threads(2);model,old,_=models()
    backup=OUT/'A1/pre_deployment_cpu';backup.mkdir(exist_ok=True)
    receipt=dict(python=sys.executable,python_version=sys.version,torch=torch.__version__,
        mkl=torch.backends.mkl.is_available(),threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),datasets=[])
    for name in ('D1','D2'):
        folder=OUT/'A1'/name;file=folder/'pairs.npz'
        with np.load(file) as z:data={k:z[k].copy() for k in z.files}
        predictions=[];oldpred=[]
        for lo in range(0,len(data['q']),1024):
            x=torch.as_tensor(np.column_stack((data['p'][lo:lo+1024],data['q'][lo:lo+1024])),dtype=torch.float32)
            with torch.inference_mode():predictions.append(model(x).numpy());oldpred.append(old(x).numpy().reshape(-1))
        pred=np.concatenate(predictions);oldp=np.concatenate(oldpred)
        parity=dict(dataset=name,pairs=len(pred),original_prediction_sign_mismatches=int(np.sum((data['prediction']>=0)!=(pred>=0))),
            original_prediction_max_abs_delta=float(np.max(abs(data['prediction']-pred))),
            old_scalar_sign_mismatches=int(np.sum((data['old_prediction']>=0)!=(oldp>=0))),
            old_scalar_max_abs_delta=float(np.max(abs(data['old_prediction']-oldp))),original_pairs_sha256=sha(file))
        target=backup/(name+'_pairs.npz')
        if not target.exists():os.link(file,target)
        for f in folder.glob('*.csv'):
            if not (backup/(name+'_'+f.name)).exists():shutil.copy2(f,backup/(name+'_'+f.name))
        data['prediction']=pred;data['old_prediction']=oldp
        temp=folder/'pairs.deployment_cpu.npz';np.savez_compressed(temp,**data);os.replace(temp,file)
        parity['deployment_pairs_sha256']=sha(file);receipt['datasets'].append(parity);tables(name,data)
        print('deployment CPU parity',parity,flush=True)
    save(OUT/'A1/deployment_cpu_receipt.json',receipt)
    if bench:
        for name in ['latency.json','local_r1_direction_latency.json','gradient_summary.json','old_gradient_summary.json']:
            source=OUT/'A1'/name
            if source.exists() and not (backup/name).exists():shutil.copy2(source,backup/name)
        timing(model,old,data,repeats=1000)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bench',action='store_true');a=p.parse_args();run(a.bench)
