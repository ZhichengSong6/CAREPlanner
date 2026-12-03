"""Replay retained QPs through the same native binary with verbose-only logging."""
import argparse,copy,json,os,re,subprocess
from pathlib import Path
from round20_protocol import stage
from run_round8_regression import load,save,digest

def run(root,tag):
 out=stage(root)/'lv3/qp_iterations'/tag;out.mkdir(parents=True,exist_ok=True)
 runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';binary=root/'.runtime_tmp/c630_build/LV3_safe/native/local_sparse_scp_planner_node';reports=[]
 for file in sorted((runtime/'outputs/c5_5_vbc_gcdf_regime').glob('*/qp_conflict_*.json')):
  original=load(file);copies=[];last=[]
  for verbose in (0,1):
   row=copy.deepcopy(original);row.setdefault('settings',{})['verbose']=verbose
   p=out/(file.stem+('_verbose.json' if verbose else '_quiet.json'));save(p,row)
   # No original input or runtime file is changed. These are explicit offline
   # copies with only console verbosity altered.
   for key in ('P','c','A','b','G','h_l','h_u','x_l','x_u'):
    if row[key]!=original[key]:raise ValueError('Replay changed a matrix')
   env=dict(os.environ);env.pop('CARE_QP_CAPTURE_DIR',None)
   process=subprocess.run([str(binary),'--replay-qp',str(p)],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,timeout=60)
   log=p.with_suffix('.log');log.write_text(process.stdout);copies.append(dict(path=str(p),sha256=digest(p),log=str(log),exit_code=process.returncode))
   jsons=[json.loads(s) for s in process.stdout.splitlines() if s.startswith('{"status":')]
   last.append(jsons[-1] if jsons else None)
  lines=(out/(file.stem+'_verbose.log')).read_text().splitlines();iteration_rows=[s for s in lines if re.match(r'^\s*\d+\s+[-+\d.]',s)]
  report=dict(source=str(file),source_sha256=digest(file),native_expected_status=original['status'],quiet=last[0],verbose=last[1],
   logging_did_not_change_final_result=bool(last[0] is not None and last[0]==last[1]),native_status_reproduced=bool(last[0] and last[0]['status']==original['status']),
   iteration_rows=iteration_rows,copies=copies,matrices_byte_values_unchanged=True)
  reports.append(report);print(tag,file.stem,'native matched',report['native_status_reproduced'],'verbose equivalent',report['logging_did_not_change_final_result'],'iterations logged',len(iteration_rows),flush=True)
 save(out/'summary.json',dict(tag=tag,binary_sha256=digest(binary),rows=reports,all_native_statuses_reproduced=all(x['native_status_reproduced'] for x in reports),
  all_verbose_results_identical=all(x['logging_did_not_change_final_result'] for x in reports),
  scope='Offline cold-start replay through actual production executable. Same sparse matrices/settings except verbosity. Console trace contains objective/residual progress; it is labelled replay rather than an invented online iteration log.'))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
