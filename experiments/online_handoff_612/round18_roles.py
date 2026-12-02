"""Full unchanged I1 audit roles on R0 holdouts; keep source commands distinct from physical q."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from round18_protocol import stage,enabled
from round18_s0 import current_table
from round9_physical_sources import Trial
from j1_brake_holdout import stop_evidence
from audit_g2_material import audit
from run_round8_regression import STUDY,load,save,digest

def one(job):
    root,cohort,file,name,model=job;target=stage(root)/'s0/full_roles'/(name+'_'+file.name)
    if target.exists():return load(target)
    try:
        trial=Trial(cohort,file);tail,physical=stop_evidence(trial)
        result=audit((cohort,file,model),trial=trial,physical_tail=tail)
        result.update(physical_stop=physical,invalid=False)
    except (ValueError,KeyError,IndexError) as e:result=dict(index=int(file.stem),invalid=True,error=type(e).__name__+': '+str(e))
    result.update(input_sha256=digest(file),cohort_label=name);save(target,result);return result

def run(root):
    enabled('CARE_ROUND18_S0');_,model=current_table(root);base=root/STUDY/'612_round17/calibration/R0';jobs=[]
    for name,cohort in [('R0_v1',base/'independent'),('R0_v2',base/'v2_all_source_phases/independent')]:
        jobs.extend((root,cohort,p,name,model) for p in sorted((cohort/'trials').glob('*.json')))
    with ProcessPoolExecutor(4) as pool:
        records=[]
        for i,row in enumerate(pool.map(one,jobs)):
            records.append(row)
            if i%20==0:print('Full I1 roles',i+1,'/',len(jobs),flush=True)
    brief=[dict(cohort=r['cohort_label'],index=r['index'],invalid=r['invalid'],error=r.get('error'),
        confirmed=len(r.get('overruns',[])),uncertain=len(r.get('uncertain',[])),outside_role_entries=len(r.get('domain',[]))) for r in records]
    save(stage(root)/'s0/full_roles_summary.json',dict(trials=len(records),records=brief,
         scope='Original I1 measured-header/signed/issued/issued-brake material origins and speed roles, with physical settling tail. Source-command e+s is separate from physical measured-source s. No refit or approval.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);a=p.parse_args();run(a.workspace)
