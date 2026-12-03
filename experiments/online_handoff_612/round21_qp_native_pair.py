"""Decision-level native solver replay of all retained LV1 QP inputs, flags off."""
import argparse,json,subprocess,os
from pathlib import Path
from round21_protocol import stage
from run_round8_regression import load,save,digest

def run(root):
 rows=load(stage(root)/'qp/summary.json')['rows'];source='c630soldwlv3014e1';files=[Path(r['source']) for r in rows if r['tag']==source]
 binaries=[root/'.runtime_tmp/c630_build/LV3_safe/native/local_sparse_scp_planner_node',root/'.runtime_tmp/c631_build/LV4/native/local_sparse_scp_planner_node'];records=[]
 env=dict(os.environ)
 for name in ('CARE_QP_FEAS_FIX','CARE_ANTI_TRAP','CARE_GLOBAL_VIEW_SEARCH','CARE_REPLAY_AUDIT_RETIME'):env[name]='false'
 for f in files:
  result=[]
  for binary in binaries:
   p=subprocess.run([str(binary),'--replay-qp',str(f)],env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60);values=[json.loads(l) for l in p.stdout.splitlines() if l.startswith('{"status":')]
   if not values:raise ValueError('No native replay decision: '+p.stdout[-500:])
   result.append(values[-1])
  records.append(dict(source=str(f),input_sha256=digest(f),baseline=result[0],candidate=result[1],identical=result[0]==result[1]))
 report=dict(source_window=source,rows=records,decisions=len(records),identical=sum(x['identical'] for x in records),binary_sha256=[digest(b) for b in binaries],scope='Actual retained LV1 sparse matrix/settings through both production native solver executables, all new switches explicitly off. This checks solver decisions; disabled builder code retains its original arithmetic/rows.');save(stage(root)/'switch_replay/native_QP_decisions.json',report);print('Native QP off replay',report['identical'],'/',len(records),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
