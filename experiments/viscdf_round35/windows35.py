"""Run authorized Round35 development windows with the frozen native launcher."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from common35 import CODE34, COHORTS, HERE35, MONITOR, OUT, ROOT, TMP, V7, WORKTREE, read, save, sha
from reuse35 import adapted


def harness():
    return adapted('launcher34', [
        ("OUT/'DK/recheck/after/completed.json'","OUT/'DK/v7_recheck/after/complete.json'"),
        ("mode['rehearsal'] and ledger['nonformal']>=8", "mode['rehearsal'] and ledger['nonformal']>=6"),
        ("ledger['formal']>=65 or ledger['nonformal']>=8", "ledger['formal']>=62 or ledger['nonformal']>=6"),
        ("('R34_'+mode['user_stack']+'.json')", "('R35_'+mode['user_stack']+'.json')"),
        ("slot=mode['index'],round=34", "slot=mode['index'],round=35"),
        ('        from km_prearm import install, verify_live',
         '        from reuse35 import known_prearm\n        module=known_prearm()\n        install,verify_live=module.install,module.verify_live'),
        ('        from km_records import enable','        from km_qualification35 import enable'),
    ],OUT=OUT)


def finalizer():
    return adapted('finalize34', [
        ('        from km_records import enable','        from km_qualification35 import enable'),
        ('    import finalize_window', "    if plan['user_stack']=='AV-R':\n        from avr_provenance35 import enable as bind_avr_receipts\n        bind_avr_receipts()\n    import finalize_window"),
        ('    from window_retention import process','    from reuse35 import retention'),
        ("    if r['user_stack']=='EtP':", "    from window_metrics35 import extra\n    summary.update(extra(folder,r,result,raw))\n    if r['user_stack']=='EtP':"),
        ("    activated=trigger(r['user_stack'],tag,raw)", """    if r['user_stack']=='AV-R':
        from window_metrics35 import random_trigger
        activated=random_trigger(folder,result['clock']['arm_clock_ns'])
    else:
        activated=trigger(r['user_stack'],tag,raw)"""),
        ("    manifest=audit/'round34_retained_audit.json'", """    km_proof=folder/'KM35_qualification.json'
    if r['known_map_diagnostic']:
        save(audit/'KM35_qualification.json',read(km_proof))
    manifest=audit/'round35_retained_audit.json'"""),
        ("    import window_retention\n    window_retention.OUT,window_retention.TMP=OUT,TMP\n    process(tag,manifest,round_number=34,retire_private=True)",
         "    retention().process(tag,manifest,round_number=35,retire_private=True)"),
        ("('R34_'+r['user_stack']+'.json')", "('R35_'+r['user_stack']+'.json')"),
        ("'R34_SCORED'", "'R35_SCORED'"),
    ],OUT=OUT,TMP=TMP)


def action(kind,cohort,index,attempt):
    from paths_config31 import OUT as active_output
    from register_windows import registration_file
    if os.environ.get('CARE_ROUND34_NAMESPACE_ACTIVE')!='1' or active_output!=OUT:
        raise RuntimeError('Round35 deployment namespace is required')
    protocol=read(OUT/'protocol.json')
    if protocol['v7_sha256']!=sha(V7) or protocol['registrations'][cohort]!=sha(registration_file(cohort)):
        raise RuntimeError('Registered data or paper manifest changed')
    online=harness()
    online.require_scope()
    record,row=online.prep(cohort,index,attempt)
    tag=record['tag']
    if not tag.startswith('c642r35'):
        raise RuntimeError('Unexpected Round35 run identity')
    if kind=='dry':
        online.check_chain(record,row)
        print('R35_DRY',cohort,tag,str(Path.cwd()),flush=True)
    else:
        online.inherited_runner(row,tag).run(cohort,index,attempt)
        save(OUT/'LC/round35.json',online.launch_counts())


def serial(cohort, first, attempt):
    from register_windows import register
    from run_round11_b import tag_for
    from workflow34 import stable_disk_after
    expected=COHORTS[cohort]
    rows=register(cohort)
    if len(rows)!=expected:
        raise RuntimeError('Registered window count changed')
    for i in range(first,expected):
        n=attempt if i==first else 1
        tag=tag_for(rows[i],n)
        receipt=OUT/'DK/window_retention'/f'{tag}.json'
        if receipt.exists():
            continue
        before=read(MONITOR)
        classified=OUT/'windows'/tag/'launch_classification.json'
        if not classified.exists():
            commands=[('launch',WORKTREE)]
            if rows[i]['rehearsal']:
                commands=[('dry',WORKTREE),('dry',ROOT)]+commands
            for kind,cwd in commands:
                subprocess.run([sys.executable,'-Bu',str(HERE35/'windows35.py'),kind,cohort,str(i),str(n)],cwd=cwd,check=True)
        if read(classified)['arm_count']!=1:
            raise RuntimeError('Unarmed attempt requires explicit review')
        subprocess.run([sys.executable,'-Bu',str(HERE35/'windows35.py'),'finish',tag],check=True)
        after=stable_disk_after(receipt.stat().st_mtime_ns)
        save(OUT/'DK/net_window'/f'{tag}.json',dict(cohort=cohort,tag=tag,before=before,after=after,
            bytes_delta=after['project_upper_bytes']-before['project_upper_bytes'],wall_ns=time.time_ns()))
        print('R35_SEQUENCE',cohort,i+1,expected,tag,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='finish':
        finalizer().finish(sys.argv[2])
    elif sys.argv[1] in ('dry','launch'):
        action(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument('cohort',choices=COHORTS)
        parser.add_argument('--first',type=int,default=0)
        parser.add_argument('--attempt',type=int,default=1)
        args=parser.parse_args()
        serial(args.cohort,args.first,args.attempt)
