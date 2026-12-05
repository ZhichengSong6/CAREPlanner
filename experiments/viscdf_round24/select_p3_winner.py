"""Resolve only the preregistered DEV mode after all six014 results exist."""
import json,statistics
from round24_common import *

def evidence():
    source=json.loads((OUT/'windows/preregistration_c2.json').read_text())['rows'];groups={m:[]for m in('F+M','F+')}
    for row in source[18:24]:
        matches=[]
        for p in(OUT/'windows').glob('*/prepared.json'):
            prepared=json.loads(p.read_text())
            if prepared.get('index')==row['index']and(p.parent/'result.json').exists():matches.append(p.parent)
        effective=[]
        for folder in matches:
            classification=folder/'launch_classification.json'
            if classification.exists()and json.loads(classification.read_text()).get('category')=='formal':effective.append(folder)
        if len(effective)!=1:raise RuntimeError('Need one effective014 result for slot '+str(row['index']))
        folder=effective[0];result=json.loads((folder/'result.json').read_text());record=json.loads((folder/'record_qualification.json').read_text())
        if not result['valid']or not result['safety_pass']or not record['qualified']:raise RuntimeError('Unqualified014 result cannot select DEV winner')
        groups[row['report_stack']].append(dict(tag=folder.name,reached=result['reached'],arrival_s=result['arrival_sim_s'],result_sha256=sha(folder/'result.json'),record_sha256=sha(folder/'record_qualification.json')))
    summary={m:dict(successes=sum(r['reached']for r in rows),median_s=statistics.median([r['arrival_s']for r in rows if r['reached']])if any(r['reached']for r in rows)else None)for m,rows in groups.items()}
    winner=min(summary,key=lambda m:(-summary[m]['successes'],summary[m]['median_s']if summary[m]['median_s']is not None else float('inf'),0 if m=='F+M'else 1))
    return dict(winner=winner,groups=groups,summary=summary,rule='Success count, then median successful arrival time; exact tie selects F+M, the stack with fewer enabled layers.',final_build_sha256=sha(OUT/'P3/final_build.json'))

def verify():
    path=OUT/'P3/winner.json';value=json.loads(path.read_text())
    if evidence()!=value:raise RuntimeError('Winner receipt no longer matches six fixed014 outcomes')
    return value

def run():
    value=evidence();p=OUT/'P3/winner.json'
    if p.exists()and json.loads(p.read_text())!=value:raise RuntimeError('Never change selected DEV stack')
    save(p,value);mode=value['winner'];key=value['final_build_sha256'][:16]
    active=OUT/'windows/active_deployment_registration.json';path=Path(json.loads(active.read_text())['file']);registration=json.loads(path.read_text())
    for row in registration['rows']:
        if row['report_group']=='DEV':row.update(report_stack=mode,runtime_build_dir=str(TMP/(mode+'_tb2_'+key)),native_record='native_'+mode+'_tb2_'+key+'.json')
    dest=OUT/'windows'/('deployment_registration_winner_'+key+'.json')
    if dest.exists()and json.loads(dest.read_text())!=registration:raise RuntimeError('Immutable DEV deployment changed')
    save(dest,registration);save(active,dict(file=str(dest),sha256=sha(dest),winner_sha256=sha(p),reason='Resolve only preregistered DEV WINNER mode after all six014 results'))
    print('Preregistered DEV winner',mode,value['summary'],flush=True)

if __name__=='__main__':run()
