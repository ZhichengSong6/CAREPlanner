"""Enroll only authorized development trials in the frozen R32 launcher format."""
from pathlib import Path
import shutil
import time
import json

from common34 import OUT, R32, ROOT, STUDY, TMP, V6, read, save, sha
from devc import BASE, CHECKS, FAMILIES, load_scene

DEV = (4,6,16,17,19,20,25,26,36,39)


def immutable(path, data):
    if path.exists() and read(path)!=data:
        raise RuntimeError('Frozen Round34 registration changed')
    if not path.exists():
        save(path,data)


def scene(index):
    desc,_=load_scene(index)
    return dict(case=desc['case'], category=desc['category'], index=index, world=BASE/f'{index:02}'/'scene.world',
                obstacles=desc['obstacles'],
                known_map_source=True, source_scene=index, world_sha256=desc['world_sha256'])


def read_variants():
    out=[]
    for index in FAMILIES:
        for target in ('B1','B2','B3','B4'):
            r=read(OUT/'DEVC'/f'{index:02d}_{target}.json')
            if sha(Path(r['world']))!=r['world_sha256'] or not r['endpoints_unchanged']:
                raise RuntimeError('Development variant identity changed')
            out.append(dict(index=1000+index*10+int(target[-1]), case=r['case'],
                 category=r['source_category'], world_sha256=r['world_sha256'],
                 world=Path(r['world']), obstacles=r['boxes'], known_map_source=True,
                 source_scene=index, target=target, actual_band=r['actual_band']))
    return out


def plan(scope,mode,description,key,repeat,smoke=False,rehearsal=False,trace=False):
    baseline=read(STUDY/'viscdf_round22/windows/preregistration.json')['rows'][9]
    filename={
        'EtP':'native_EtP_v14.json' if scope!='SMOKE' else 'native_EtP_v13.json',
        'F0L-KM':'native_F0L_KM.json',
    }.get(mode,'native_'+mode+'_scope2.json')
    native=read(OUT/'c'/filename)
    report_stack='F0L' if mode=='F0L-KM' else mode
    return dict(baseline, round=32, experiment_round=34, series='windows',stage='windows',kind='main',
        stack='F0L',model_payload_audit=False,window_sim_s=60,seed=2026112620,
        case=description['case'],scene='baseline',repeat=repeat,group='r34'+key,report_group=scope,
        report_stack=report_stack,user_stack=mode, rehearsal=rehearsal,deployment_smoke=smoke,
        generated_scene_index=description['index'],generated_world=str(description['world']),
        generated_world_sha256=description['world_sha256'],generated_obstacles=description['obstacles'],
        generated_category=description['category'],generated_version='R34-development-only',
        GEN_C_passed=True,generated_manifest_sha256=sha(CHECKS),native_record=filename,
        runtime_build_dir=str(Path(native['source_tree']).parent),planning_file_trace=trace,
        known_map_diagnostic=mode=='F0L-KM',source_scene=description['source_scene'],
        channel_intended_band=description.get('target'),channel_actual_band=description.get('actual_band'))


def init():
    (OUT/'c').mkdir(parents=True,exist_ok=True)
    for name in ('F0L_scope2','AV-R_scope2','AV-RG_scope2','EtP_v13'):
        f=R32/'c'/('native_'+name+'.json')
        dest=OUT/'c'/f.name
        if not dest.exists():
            shutil.copyfile(f,dest)
        if sha(dest)!=sha(f):
            raise RuntimeError('Frozen manifest differs')
    for relative in ('build/stock_output_gate.json','controller/baseline.json',
                     'checks/readiness_pipe.json','runtime_inputs/legacy_protocol.json',
                     'revision_C/legacy_missing_dependencies.json'):
        dest=OUT/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            shutil.copyfile(R32/relative,dest)
        if sha(dest)!=sha(R32/relative):
            raise RuntimeError('Frozen deployment receipt differs')
    protocol=OUT/'protocol.json'
    if not protocol.exists():
        save(protocol,dict(round=34,wall_ns=time.time_ns(),V6_sha256=sha(V6),V1=True,V25=False,
            only_development=True,known_map_input_only_to_diagnostic_mapper=True,
            formal_limit=65,nonformal_limit=8,max_stage_releases=3,no_test_data_access=True))
    originals={i:scene(i) for i in DEV}
    variants=read_variants()
    cohorts={
       'SMOKE':[plan('SMOKE',m,originals[i],key+str(i),1,smoke=True,rehearsal='SMOKE')
            for m,ids,key in [('F0L',DEV,'sf'),('AV-R',(6,19),'sr'),('AV-RG',(6,19),'sg'),('EtP',(6,19),'se')]
            for i in ids],
       'CLEAN':[plan('CLEAN','F0L',originals[4],'rhc',1,rehearsal='R-CLEAN')],
       'ETP_RH':[plan('ETP_RH','EtP',originals[4],'rhe',1,rehearsal='R-EtP',trace=True)],
       'ETP_DEV':[plan('ETP_DEV','EtP',originals[i],f'et{i}',1,trace=i in (4,16)) for i in (4,16,20,36)],
       'LADDER':[plan('LADDER','F0L',r,f'g{r["index"]}',repeat) for r in variants for repeat in (1,2)],
       'KM_RH':[plan('KM_RH','F0L-KM',originals[4],'rhk',1,rehearsal='R-KM',trace=True)],
       'KM_DEV':[plan('KM_DEV','F0L-KM',r,f'km{r["index"]}',1,trace=True)
            for r in [*(originals[i] for i in FAMILIES),*variants]],
    }
    for cohort,entries in cohorts.items():
        for i,r in enumerate(entries):
            r['index']=i
        immutable(OUT/'windows'/f'preregistration_{cohort}.json',
                  dict(round=34,cohort=cohort,rows=entries,formal_start_limit=65,
                  non_motion_start_limit=8,no_test=True))
    print('ROUND34_ENROLLED',[(name,len(rows)) for name,rows in cohorts.items()],flush=True)


if __name__=='__main__':
    init()
