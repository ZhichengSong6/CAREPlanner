"""Serial fixed registrations; stop on any launch/review/qualification failure.

Never retries a task or invents an attribution. Safe unreached windows remain
complete (losslessly packed) until their actual traces have been reviewed.
"""
import argparse,subprocess,sys
from round25_common import *

def run(cohort,first,last):
    base=Path(__file__).resolve().parent
    for index in range(first,last):
        if(OUT/'online_stop.json').exists():raise RuntimeError('Safety stop retained')
        print('BATCH fixed formal',cohort,index,flush=True)
        subprocess.run([sys.executable,'-u',str(base/'run_registered_window.py'),str(index),'--cohort',cohort],check=True,cwd=WORKTREE)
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
    p=argparse.ArgumentParser();p.add_argument('cohort',choices=['AVR_A','AVG','AVRG','GEN']);p.add_argument('first',type=int);p.add_argument('last',type=int);a=p.parse_args();run(a.cohort,a.first,a.last)
