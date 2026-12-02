"""Complete physical, ledger and progress reports for registered sixty-second diagnostics."""
import argparse,os,traceback
from pathlib import Path
from run_round8_regression import STUDY,load,save
from score_round11_b import score
from round15_scores import ledger
from round16_progress import analyze as progress

def run(root,series):
 out=root/STUDY/'612_round16';folder=out/series;reports=[]
 os.environ['CARE_DIAGNOSTIC_SCORE_UNRESOLVED']='true'
 for path in sorted((folder/'attempts').glob('*.json')):
  entries=[x for x in load(path) if x.get('armed') and x.get('archive_sha256') and x.get('physics_ticks')==60001]
  for entry in entries:
   tag=entry['tag'];dest=folder/'metrics'/tag/'metrics.json'
   try:
    if not dest.exists():score(root,folder,entry,allow_diagnostic=True)
    book=out/'ledger'/tag/'summary.json'
    if not book.exists():ledger(root,folder,entry)
    pg=out/'pg'/(tag+'.json')
    if not pg.exists():save(pg,progress(root,tag))
    result=dict(tag=tag,metrics=str(dest),ledger=load(book),progress=load(pg));print(tag,'scored',flush=True)
   except Exception as exc:
    result=dict(tag=tag,error=str(exc),traceback=traceback.format_exc());print(result,flush=True)
   reports.append(result);save(out/(series+'_score_progress.json'),reports)
 return reports

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--series',choices=['windows','f_windows','f_verified'],default='windows');a=p.parse_args();run(a.workspace,a.series)
