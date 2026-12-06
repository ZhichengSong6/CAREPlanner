"""Serial fixed registrations; stop on any launch/review/qualification failure.

Never retries a task or invents an attribution. Safe unreached windows remain
complete (losslessly packed) until their actual traces have been reviewed.
"""
import argparse,subprocess,sys
from round25_common import *

def run(cohort,first,last,attempt=1):
    base=Path(__file__).resolve().parent
    if attempt<1:raise RuntimeError('Attempt numbers start at1')
    if attempt!=1 and last-first!=1:raise RuntimeError('A pre-motion retry must name exactly one fixed task')
    reg=json.loads((OUT/'windows'/('preregistration_'+cohort+'.json')).read_text())
    if first<0 or last<=first or last>len(reg['rows']):raise RuntimeError('Invalid fixed task range')
    for index in range(first,last):
        if(OUT/'online_stop.json').exists():raise RuntimeError('Safety stop retained')
        row=reg['rows'][index]
        if row.get('rehearsal'):raise RuntimeError('Formal batch cannot consume a rehearsal row')
        from launch_evidence import counts
        from start_gate import check
        used=counts();gate=check(row['report_stack'],first=used['formal']==0)
        cap=[]
        if used['pending']:cap.append('Unresolved prior launch classification')
        if used['formal']>=40 or used['non_motion']>=10:cap.append('Launch allowance exhausted')
        if not gate['allowed']or cap:
            pause=dict(cohort=cohort,index=index,attempt=attempt,reasons=gate['reasons']+cap,
                disk=gate['disk'],launcher_invoked=False,new_start_counted=False,wall_ns=time.time_ns())
            save(OUT/'windows'/('batch_preflight_pause_'+str(time.time_ns())+'.json'),pause)
            print('BATCH paused before launcher',cohort,index,pause['reasons'],flush=True);return
        earlier=[]
        for prepared in(OUT/'windows').glob('*/prepared.json'):
            p=json.loads(prepared.read_text());name=Path(p['environment'].get('CARE_ROUND25_REGISTRATION_FILE','')).name
            if p['index']!=index or not(name=='preregistration_'+cohort+'.json'or name.startswith('deployment_'+cohort+'_')):continue
            classification=prepared.parent/'launch_classification.json'
            if classification.exists():earlier.append(json.loads(classification.read_text()))
        if any(r['category']=='formal'for r in earlier):raise RuntimeError('Fixed task already has a formal result; no rerun')
        if attempt!=1 and(not earlier or any(r['category']!='non_motion'for r in earlier)):raise RuntimeError('Only documented pre-motion failures may use this retry path')
        if attempt==1 and earlier:raise RuntimeError('Use an explicit numbered retry for a documented pre-motion failure')
        print('BATCH fixed formal',cohort,index,flush=True)
        subprocess.run([sys.executable,'-u',str(base/'run_registered_window.py'),str(index),'--cohort',cohort,'--attempt',str(attempt)],check=True,cwd=WORKTREE)
        reg=json.loads((OUT/'windows'/('preregistration_'+cohort+'.json')).read_text());row=reg['rows'][index]
        # Recover the actual tag by its immutable registration/index, not a
        # task-name guess; exactly one start is permitted in this batch.
        candidates=[]
        for prepared in(OUT/'windows').glob('*/prepared.json'):
            p=json.loads(prepared.read_text())
            registration=p['environment'].get('CARE_ROUND25_REGISTRATION_FILE','')
            if p['index']==index and ('preregistration_'+cohort+'.json' in registration or 'deployment_'+cohort+'_' in registration):
                if(prepared.parent/'result.json').exists():candidates.append(prepared.parent)
        if len(candidates)!=1:raise RuntimeError('Nonunique formal task identity')
        folder=candidates[0];tag=folder.name
        steps=[('pack_completed_maps.py',tag),('compress_sensor_journals.py',tag),('remove_duplicate_csv.py',tag),('compress_contacts.py','--round25'),('archive_inactive_roslogs.py',)]
        if(folder/'native_original.zip').exists():steps.append(('window_storage.py',tag))
        for args in steps:
            subprocess.run([sys.executable,'-u',str(base/args[0]),*args[1:]],check=True,cwd=WORKTREE)
        print('BATCH complete fixed formal',cohort,index,tag,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cohort',choices=['AVR_A','AVG','AVRG','GEN']);p.add_argument('first',type=int);p.add_argument('last',type=int);p.add_argument('--attempt',type=int,default=1);a=p.parse_args();run(a.cohort,a.first,a.last,a.attempt)
