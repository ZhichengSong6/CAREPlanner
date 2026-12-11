"""Enroll and run the separately qualified AV-G rehearsal."""
import json
import os
from pathlib import Path
import shutil
import sys

from common36 import CODE, OUT, R32, R35, ROOT, TMP, V8, freeze, read, save, sha
from enroll import scene
from reuse35 import adapted

COHORT='AVG_RH'


def enroll():
    import enroll as r34
    apr=R32/'c/native_AV-G_scope2.json'
    roster=adapted('enroll', [],OUT=OUT)
    references=['build/stock_output_gate.json','controller/baseline.json','checks/readiness_pipe.json',
                'runtime_inputs/legacy_protocol.json','revision_C/legacy_missing_dependencies.json',
                'NOLEAK/low_overhead_probe.json','windows/preregistration_SMOKE.json','PREFLT/latest_static.json']
    references.extend(str(p.relative_to(R35)) for p in (R35/'SMOKE/qualified').glob('*.json'))
    prereq={x:R35/x for x in references}
    prereq['c/'+apr.name]=apr
    for label,source in prereq.items():
        target=OUT/label
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            shutil.copyfile(source,target)
        if sha(target)!=sha(source):
            raise RuntimeError(f'Frozen input changed {label}')
    row=roster.plan(COHORT,'AV-G',scene(4),'rg',1,rehearsal='R-AVG',trace=True)
    row.update(group='r36rg',experiment_round=36,generated_version='R36-development-only',formal_repeat=1,index=0)
    freeze(OUT/'windows'/f'preregistration_{COHORT}.json',dict(round=36,cohort=COHORT,
           rows=[row],formal_start_limit=148,non_motion_start_limit=8,no_test=True))
    boot=TMP/'bootstrap'
    boot.mkdir(parents=True,exist_ok=True)
    save(boot/'config.json',dict(code32=str(CODE.parent/'viscdf_round32'),round_output=str(OUT),
                               temporary=str(TMP/'launcher')))
    (boot/'sitecustomize.py').write_text(f'import sys\nsys.path.insert(0,{str(CODE)!r})\n'
                                      'from namespace36 import activate\nactivate()\n')


def runner():
    return adapted('launcher34', [
        ("OUT/'DK/recheck/after/completed.json'", "OUT/'DK/v8_verified.json'"),
        ("ledger['formal']>=65", "ledger['formal']>=148"),
        ("slot=mode['index'],round=34", "slot=mode['index'],round=36"),
    ],OUT=OUT)


def postprocess(tag):
    from window_retention import process
    m=adapted('finalize34',[
        ("    activated=trigger(r['user_stack'],tag,raw)", """    qualification=read(folder/'record_qualification.json')
    from query_role_counts import counts
    roles=counts(folder,result['clock']['arm_clock_ns'],result['clock']['cutoff_ros_ns'])
    activated=dict(kind='AV-G native geometry guidance and VisCDF candidate selection',roles=roles,
                   passed=qualification['qualified'] and roles['selection_VisCDF_queries']>0 and
                   roles['guidance_VisCDF_queries']==0)"""),
        ("    manifest=audit/'round34_retained_audit.json'","    manifest=audit/'round36_retained_audit.json'"),
        ("    import window_retention\n    window_retention.OUT,window_retention.TMP=OUT,TMP\n    process(tag,manifest,round_number=34,retire_private=True)",
         "    retain_avg(tag,manifest)"),
        ("('R34_'+r['user_stack']+'.json')","('R36_'+r['user_stack']+'.json')"),
        ("'R34_SCORED'","'R36_SCORED'"),
    ],OUT=OUT,TMP=TMP,retain_avg=retain)
    m.finish(tag)


def retain(tag, audit):
    retention=adapted('window_retention',[("tag.startswith('c642r34')","tag.startswith('c642r36')")],OUT=OUT,TMP=TMP)
    retention.process(tag,audit,round_number=36,retire_private=True)


def verify_v8():
    rows=read(V8)['outputs']
    if len(rows)!=94 or any(sha(r['file'])!=r['sha256'] for r in rows):
        raise RuntimeError('Protected v8 file differs')
    save(OUT/'DK/v8_verified.json',dict(qualified=True,files=len(rows),manifest_sha256=sha(V8)))


def action(mode,attempt):
    if os.environ.get('CARE_ROUND34_NAMESPACE_ACTIVE')!='1':
        raise RuntimeError('Round 36 deployment namespace required')
    verify_v8()
    m=runner()
    m.require_scope()
    record,row=m.prep(COHORT,0,attempt)
    tag=record['tag']
    if not tag.startswith('c642r36rg') or row['user_stack']!='AV-G':
        raise RuntimeError('Unregistered Round 36 run identity')
    if mode=='dry':
        m.check_chain(record,row)
        print('R36_DRY',tag,Path.cwd(),flush=True)
    else:
        m.inherited_runner(row,tag).run(COHORT,0,attempt)
        save(OUT/'LC/round36.json',m.launch_counts())
        postprocess(tag)


if __name__=='__main__':
    if sys.argv[1]=='enroll':
        enroll()
    elif sys.argv[1]=='finish':
        postprocess(sys.argv[2])
    else:
        action(sys.argv[1],int(sys.argv[2]))
