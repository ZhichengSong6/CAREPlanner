"""Replay all retained gradient searches in the actual deployment CPU build."""
import hashlib
import json
import os
import time
import numpy as np
import torch
from common import OUT,ROOT,SWITCHES,sha,save
from a1_gradient import Oracle,make_runtime,UnionBranches
from a1_evaluate import models


def run():
    for flag in SWITCHES:os.environ[flag]='false'
    torch.set_num_threads(2);torch.set_num_interop_threads(2);oracle=Oracle();runtime,full=make_runtime(oracle)
    _,old,_=models();old.forward_union=lambda x:old(x).reshape(-1)
    original=runtime.model;mask=runtime.sensor_masks;records=[]
    target=OUT/'A1/deployment_gradient_replay.jsonl';began=time.monotonic()
    with target.open('w') as stream:
        for name,file,model in [('R1','gradient_rows.jsonl',full),('old_scalar','old_gradient_rows.jsonl',old)]:
            rows=[json.loads(l) for l in (OUT/'A1'/file).read_text().splitlines()]
            for number,row in enumerate(rows):
                head=row['head'];runtime.model=UnionBranches(model) if head==0 else original
                runtime.sensor_masks=torch.ones_like(mask) if head==0 else mask
                q=np.array(row['q'][0]);p=np.array(row['p']);answer=runtime._optimize_branch(torch.tensor(p[None],dtype=torch.float32),
                    torch.tensor(q[None],dtype=torch.float32),max(0,head-1),geometry_guided=False)
                path=[q.tolist()]+[r['q'] for r in answer['projection_history'][1:]]
                if answer['root_found']:path.append(answer['q_zero'])
                path+=[r['q'] for r in answer['ascent_history']]
                array=np.asarray(path,dtype='<f8');equal=np.array_equal(array,np.asarray(row['q']))
                chosen=np.array_equal(np.asarray(answer['q_candidate']),np.asarray(row['selected_candidate']))
                if not equal or not chosen:raise RuntimeError('Deployment CPU gradient path differs '+name+' '+str(number))
                record=dict(model=name,head=head,source_index=row['source_index'],moves=len(path)-1,path_bitwise_equal=True,
                    selected_candidate_bitwise_equal=True,path_sha256=hashlib.sha256(array.tobytes()).hexdigest())
                stream.write(json.dumps(record)+'\n');records.append(record)
                if number%250==0:print(name,number,'/',len(rows),'elapsed_s',round(time.monotonic()-began,1),flush=True)
    save(OUT/'A1/deployment_gradient_replay.json',dict(passed=True,records=len(records),R1_records=sum(r['model']=='R1' for r in records),
        old_records=sum(r['model']=='old_scalar' for r in records),torch=torch.__version__,threads=torch.get_num_threads(),
        all_paths_and_selected_candidates_bitwise_equal=True,previous_O2_O3_labels_remain_exactly_applicable=True,
        receipt_sha256=sha(target),elapsed_s=time.monotonic()-began))


if __name__=='__main__':run()
