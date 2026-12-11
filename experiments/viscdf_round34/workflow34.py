"""Serial benchmark windows. A recoverable exception returns control to the operator."""
import os
from pathlib import Path
import subprocess
import sys
import time

from common34 import HERE,MONITOR,OUT,WORKTREE,ROOT,read,save

SECTIONS = {
    'CLEAN':(1,'R-CLEAN'),
    'ETP_RH':(1,'EtP rehearsal'),
    'ETP_DEV':(4,'EtP development'),
    'LADDER':(32,'F0L development ladder'),
    'KM_RH':(1,'known-map rehearsal'),
    'KM_DEV':(20,'known-map diagnostic'),
}

def run_script(name,*args,cwd=WORKTREE):
    subprocess.run([sys.executable,'-Bu',str(HERE/name),*map(str,args)],cwd=cwd,check=True)


def stable_disk_after(retirement_ns,limit_s=45):
    deadline=time.monotonic()+limit_s
    while time.monotonic()<deadline:
        row=read(MONITOR)
        scan=read(MONITOR.with_name('whole_latest.json'))
        if (row['whole_scan_id']==scan['scan_id'] and scan['began_wall_ns']>=retirement_ns and
                row['project_upper_bytes'] is not None and
                row['record_gap_s']<=4 and not row['pause_starts']):
            return row
        time.sleep(1)
    raise RuntimeError('Disk scan has not caught up with the retired window')


def run(cohort,first,attempt):
    if os.environ.get('CARE_ROUND34_NAMESPACE_ACTIVE')!='1':
        raise RuntimeError('Wrong Round34 process context')
    from register_windows import register
    from run_round11_b import tag_for
    count,phase=SECTIONS[cohort]
    rows=register(cohort)
    if len(rows)!=count:
        raise RuntimeError('Phase rows unmatched')
    for index in range(first,count):
        use_attempt=attempt if index==first else 1
        tag=tag_for(rows[index],use_attempt)
        if (OUT/'RESULTS'/f'{tag}.json').exists():
            finished=OUT/'DK/window_retention'/f'{tag}.json'
            if not finished.exists():
                raise RuntimeError('Existing result is missing retirement review')
            continue
        before=read(MONITOR)
        if (OUT/'contact_stop.json').exists() or (OUT/'SAFETY/stop.json').exists():
            raise RuntimeError('No further launches after safety floor')
        classified=OUT/'windows'/tag/'launch_classification.json'
        if not classified.exists():
            if rows[index]['rehearsal']:
                for cwd in (WORKTREE,ROOT):
                    run_script('launcher34.py','prepare',cohort,index,'--attempt',use_attempt,cwd=cwd)
            run_script('launcher34.py','window',cohort,index,'--attempt',use_attempt)
        launch=read(classified)
        if launch.get('arm_count')!=1:
            raise RuntimeError('Attempt is classified without arm; requires explicit evidence review')
        run_script('finalize34.py',tag)
        retention_path=OUT/'DK/window_retention'/f'{tag}.json'
        after=stable_disk_after(retention_path.stat().st_mtime_ns)
        returned=read(OUT/'RESULTS'/f'{tag}.json')
        retention=read(retention_path)
        audit_index=OUT/'decision_audit'/tag/'round34_retained_audit.json'
        audit_bytes=audit_index.stat().st_size+sum(row['bytes'] for row in read(audit_index)['files'])
        net_bytes=after['project_upper_bytes']-before['project_upper_bytes']
        retained_bytes=(retention.get('core_bytes') or 0)+audit_bytes
        save(OUT/'DK/net_window'/f'{tag}.json',dict(cohort=cohort,tag=tag,
          round_phase=phase,before=before,after=after,estimated_net_bytes=net_bytes,audit_bytes=audit_bytes,
          net_ratio_to_core_and_audit=net_bytes/retained_bytes,
          retained_core_bytes=retention.get('core_bytes'),private_removed=retention.get('private_directory_removed'),
          wall_ns=time.time_ns(),reached=returned['reached']))
        print('R34_SEQUENCE',cohort,index+1,count,tag,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('cohort',choices=SECTIONS)
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--attempt',type=int,default=1)
    a=p.parse_args()
    run(a.cohort,a.first,a.attempt)
