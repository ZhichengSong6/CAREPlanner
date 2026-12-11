"""Assemble reproducible Round35 tables and keep all ninety v7 outputs byte-identical."""
import collections
import json
from pathlib import Path
import shutil
import statistics
import zipfile

from common35 import COHORTS, OUT, R32, R34, V7, read, save, sha
from layout35 import archived_packet
from window_metrics35 import retained_first_ten, seeing


def classify(n):
    if n>=6:
        return 'complete-map intervention restored most trials; prioritize visibility diagnostics'
    if n<=2:
        return 'complete-map intervention restored at most two; prioritize route search and escape'
    return 'mixed; report each scenario family separately'


def results():
    by=collections.defaultdict(list)
    if not (OUT/'windows/starts.jsonl').is_file():
        return by
    for line in (OUT/'windows/starts.jsonl').read_text().splitlines():
        entry=json.loads(line)
        tag=entry['tag']
        file=OUT/'RESULTS'/f'{tag}.json'
        retention=OUT/'DK/window_retention'/f'{tag}.json'
        if file.is_file() and retention.is_file():
            measured=read(file)
            if entry['cohort'].startswith('KM'):
                measured['first_10_s']=retained_first_ten(archived_packet(OUT,tag))
            by[entry['cohort']].append(dict(measured,result_sha256=sha(file)))
    return by


def historical():
    starts={x['tag']:x for x in map(json.loads,(R34/'windows/starts.jsonl').read_text().splitlines())}
    rows=read(R34/'windows/preregistration_LADDER.json')['rows']
    rec={}
    for old in read(R34/'PKG/v7/corridor_results.json'):
        registration=rows[starts[old['tag']]['index']]
        key=(old['scene_idx'],registration['repeat'])
        packet=R34/'paper_windows/round34'/f"{old['tag']}.zip"
        with zipfile.ZipFile(packet) as archive:
            d4=seeing(json.loads(archive.read('optics/D4.json')))
        rec[key]=dict(old,selected_sensor_3s=d4,repeat=key[1],intended_band=registration['channel_intended_band'],
                      core_sha256=sha(packet))
    if len(rec)!=32:
        raise RuntimeError('Paired historical F0L denominator is incomplete')
    return rec


def compare_avr(windows):
    old=historical()
    new={(r['scene_idx'],r['repeat']):r for r in windows}
    rows=[]
    for key,baseline in sorted(old.items()):
        avr=new.get(key)
        paired=bool(avr and avr['reached'] and baseline['reached'])
        ratio=avr['arrival_sim_s']/baseline['arrival_sim_s'] if paired else None
        rows.append(dict(family=baseline['source_scene'],variant=baseline['intended_band'],repeat=key[1],
                         F0L=baseline,AVR=avr,AVR_to_F0L_ratio=ratio))
    ratios=[r['AVR_to_F0L_ratio'] for r in rows if r['AVR_to_F0L_ratio'] is not None]
    outcomes={}
    for mode in ('F0L','AVR'):
        trials=[r[mode] for r in rows if r[mode] is not None]
        seen=sum(r['selected_sensor_3s']['seen'] for r in trials)
        denom=sum(r['selected_sensor_3s']['observed'] for r in trials)
        outcomes[mode]=dict(arrived=sum(r['reached'] for r in trials),n=len(trials),selected_sensor_seen=seen,
                            selected_sensor_observed=denom,selected_sensor_rate=seen/denom if denom else None)
    return dict(development_only=True,rows=rows,complete=len(new)==32,n_joint_arrivals=len(ratios),
                median_ratio=statistics.median(ratios) if ratios else None,outcomes=outcomes)


def compare_known(windows,rehearsals):
    cases=[r for r in windows if r['scene_idx']<1000]
    families={i:dict(arrived=sum(r['reached'] for r in cases if r['source_scene']==i),
                     n=sum(r['source_scene']==i for r in cases)) for i in (6,19,26,39)}
    failed={(6,'B1'),(19,'B1'),(19,'B2'),(39,'B3')}
    return dict(diagnostic_only=True,windows=windows,rehearsals=rehearsals,original_families=families,
                original_arrived=sum(r['reached'] for r in cases),original_n=len(cases),
                decision=classify(sum(r['reached'] for r in cases)) if len(cases)==8 else 'incomplete',
                previously_unsuccessful_variants=[r for r in windows if (r['source_scene'],r['intended_band']) in failed])


def verify_outputs(manifest):
    if any(sha(x['file'])!=x['sha256'] for x in manifest['outputs']):
        raise RuntimeError('Paper output bytes do not match the manifest')


def original_online():
    references=read(R32/'P1/reference_facts.json')['rows']
    observations={}
    for row in references:
        if row['scene'] not in (6,19,26,39):
            continue
        sources=[dict(row,round=32,source=dict(file=row['result_file'],sha256=row['result_sha256'])),
                 *row['historical']]
        for run in sources:
            if sha(run['source']['file'])!=run['source']['sha256']:
                raise RuntimeError('Original layout online evidence changed')
        observations[row['scene']]=[
            {key:run[key] for key in ('round','tag','reached','arrival_sim_s','source')}
            for run in sorted(sources,key=lambda run:run['round'])]
    return observations


def run():
    from disk35 import reconstruct_v7
    reconstruct_v7('v8_check')
    savepath=OUT/'PKG/v8'
    baseline=read(V7)
    verify_outputs(baseline)
    files=[]
    for row in baseline['outputs']:
        path=Path(row['file'])
        dest=savepath/'v7'/path.relative_to(V7.parent)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
        files.append(dict(name='v7/'+row['name'],file=str(dest),sha256=row['sha256']))
    observations=results()
    known=compare_known(observations['KM_DEV'],observations['KM_RH'])
    avr=compare_avr(observations['AVR_DEV'])
    index=collections.defaultdict(list)
    for row in known['windows']:
        index[row['scene_idx']].append(row)
    originals=original_online()
    layout=[]
    for file in sorted((OUT/'LAYOUT/rows').glob('*.json')):
        row=read(file)
        if row['variant'] is None:
            row['historical_f0l']=originals[row['scene_idx']]
        for field,root in [('original_reference',R32),('variant_reference',R34)]:
            reference=row[field]
            if reference is not None:
                packet=archived_packet(root,reference['tag'])
                if sha(packet)!=reference['core_sha256']:
                    raise RuntimeError('Layout reference package changed')
                reference['first_10_s']=retained_first_ten(packet)
        km=index[row['scene_idx']]
        row.update(known_map=dict(arrived=sum(x['reached'] for x in km),n=len(km)) if km else None)
        layout.append(row)
    etp=OUT/'ETP/time_breakdown.json'
    tables={'known_map':known,'layouts':layout,'AVR_paired':avr,'EtP_time':read(etp) if etp.is_file() else None}
    for name,table in tables.items():
        dest=savepath/(name+'.json')
        save(dest,table)
        files.append(dict(name=name,file=str(dest),sha256=sha(dest)))
    missing={name:COHORTS[name]-len(observations[name]) for name in COHORTS if len(observations[name])<COHORTS[name]}
    if len(layout)!=20:
        missing['layouts']=20-len(layout)
    if tables['EtP_time'] is None:
        missing['EtP_time']=5
    manifest=dict(version='v8',development_only=True,v7_manifest_sha256=sha(V7),
                  unchanged_v7_outputs=90,outputs=files,missing=missing)
    verify_outputs(manifest)
    save(savepath/'manifest.json',manifest)
    print('R35_PACKAGE_V8',len(files),sha(savepath/'manifest.json'),missing,flush=True)


if __name__=='__main__':
    run()
