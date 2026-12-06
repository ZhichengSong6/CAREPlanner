"""Aggregate independently recorded physical gates; never starts a window."""
import json
from round24_common import *

def run():
    identity=sha(OUT/'P3/final_build.json');checks={};receipts={}
    cohort=json.loads((OUT/'qualification/TB2_M.json').read_text()).get('cohort')
    if cohort not in ('V3','V4'):raise RuntimeError('No independent active model qualification')
    for name,relative in [('validation','P3/S2/'+cohort+'_distance/result.json'),('danger','P3/S2/danger/result.json'),('boundary','P3/S2/boundary/result.json'),('S3','P3/S3/result.json'),('events','P3/S3/shared_latch_event_proof.json'),('S4','P3/S4/result.json'),('S1','P3/S1/result.json')]:
        p=OUT/relative
        if not p.exists():checks[name]=False;continue
        value=json.loads(p.read_text());checks[name]=value.get('qualified')is True and value.get('final_build_sha256')==identity;receipts[name]=dict(file=str(p),sha256=sha(p),value=value)
    if 'danger'in receipts:checks['danger_enrollment']=receipts['danger']['value']['valid']>=50
    else:checks['danger_enrollment']=False
    s2=all(checks.get(k,False)for k in('validation','danger','danger_enrollment','boundary'))
    if s2:save(OUT/'qualification/S2.json',dict(qualified=True,final_build_sha256=identity,validation_cohort=cohort,evidence={k:{a:b for a,b in receipts[k].items()if a!='value'}for k in('validation','danger','boundary')},scope='Independent '+cohort+' actual material traces plus final-build production dangerous and independently certified boundary injections.'))
    if checks.get('S3')and checks.get('events'):
        if receipts['S3']['value']['trials']!=receipts['events']['value']['trials']:checks['events']=False
        else:save(OUT/'qualification/S3.json',dict(qualified=True,final_build_sha256=identity,result_sha256=receipts['S3']['sha256'],all_output_tiers_sha256=receipts['events']['sha256']))
    for role in('M','S'):
        checks['frozen_'+role]=json.loads((OUT/'P3/final_build.json').read_text())['role_sha256'][role]==sha(OUT/'TB2'/('e_'+role+'.json'))
    qualified=all(checks.values())and s2
    summary=dict(qualified=qualified,final_build_sha256=identity,checks=checks,evidence={k:{a:b for a,b in v.items()if a!='value'}for k,v in receipts.items()},component_release=False)
    save(OUT/'P3/aggregate.json',summary)
    if qualified:save(OUT/'qualification/P3.json',summary)
    print('P3 exact-final physical qualification',qualified,checks,flush=True)
    if not qualified:raise RuntimeError('Physical gate incomplete; no F+ task start')

if __name__=='__main__':run()
