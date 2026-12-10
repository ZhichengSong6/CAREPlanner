"""Read-only historical/current F0L comparison. No task, retry or gate mutation."""
import json,zipfile
from pathlib import Path
import numpy as np
from common32 import OUT,STUDY,save,sha,time


def result(root,tag):
    path=root/'windows'/tag/'result.json'
    if path.exists():return json.loads(path.read_text()),dict(file=str(path),sha256=sha(path))
    packet=root/'paper_windows'/root.name.replace('viscdf_','')/(tag+'.zip')
    with zipfile.ZipFile(packet) as z:return json.loads(z.read('window/result.json')),dict(file=str(packet),sha256=sha(packet))


def run():
    registry=OUT/'windows/preregistration_REF.json';rows=json.loads(registry.read_text())['rows']
    current=[];missing=[]
    for index,row in enumerate(rows):
        candidates=[]
        for p in (OUT/'windows').glob('*/prepared.json'):
            d=json.loads(p.read_text())
            if d['index']==index and d['environment'].get('CARE_ROUND25_COHORT')=='REF' and (p.parent/'result.json').exists():candidates.append(p.parent)
        if not candidates:missing.append(index);continue
        if len(candidates)!=1:raise RuntimeError('Ambiguous scientific row')
        folder=candidates[0];r=json.loads((folder/'result.json').read_text())
        entry=dict(index=index,tag=folder.name,scene=row.get('generated_scene_index'),case=row['case'],layout=row['scene'],
            category=row.get('generated_category'),reached=r['reached'],arrival_sim_s=r['arrival_sim_s'],
            final_distance_cm=r['final_distance_cm'],
            d_min_mm=r['d_min_m']*1000,RTF_median=r.get('RTF_median'),RTF_min=r.get('RTF_min'),
            contacts=r['moving_contact_frames'],continuations=r['original_continuations'],
            result_file=str(folder/'result.json'),result_sha256=sha(folder/'result.json'),historical=[])
        if index<10:
            root=STUDY/'viscdf_round29'
            for old in (root/'windows').glob('*/result.json'):
                historical=json.loads(old.read_text())
                if old.parent.name.startswith('c639g%02d'%entry['scene']) and historical.get('generated_scene_index')==entry['scene'] and historical.get('user_stack',historical.get('stack','F0L'))=='F0L':
                    value,source=result(root,old.parent.name);entry['historical'].append(dict(round=29,tag=old.parent.name,reached=value['reached'],arrival_sim_s=value['arrival_sim_s'],RTF_median=value.get('RTF_median'),RTF_min=value.get('RTF_min'),source=source))
        else:
            root=STUDY/'viscdf_round26'
            for old in (root/'windows').glob('c636fl*/result.json'):
                prepared=json.loads((old.parent/'prepared.json').read_text())
                w=prepared['window']
                if w['case']==entry['case'] and w['configuration']==entry['layout']:
                    value,source=result(root,old.parent.name);entry['historical'].append(dict(round=26,tag=old.parent.name,reached=value['reached'],arrival_sim_s=value['arrival_sim_s'],RTF_median=value.get('RTF_median'),RTF_min=value.get('RTF_min'),source=source))
        if (folder/'progress_attribution_evidence.json').exists():entry['progress']=json.loads((folder/'progress_attribution_evidence.json').read_text())
        current.append(entry)
    simple=[r for r in current if r['scene'] in (4,16,17,20,25,36)]
    old=[r for r in current if r['index']>=10]
    complete=not missing
    environment_decline=None if not complete else sum(r['reached'] for r in simple)<5 or sum(r['reached'] for r in old)<8
    output=dict(rows=current,missing_indices=missing,complete=complete,
        reached=sum(r['reached'] for r in current),reference_rows=len(current),
        simple_reached=sum(r['reached'] for r in simple),simple_denominator=len(simple),
        old_reached=sum(r['reached'] for r in old),old_denominator=len(old),
        P3_blocked_pending_environment_investigation=environment_decline,
        no_new_window_started=True,registration_sha256=sha(registry),wall_ns=time.time_ns())
    save(OUT/'P1/reference_facts.json',output)
    print('REFERENCE_FACTS',len(current),'/19 reached',output['reached'],'environment_decline',environment_decline,flush=True)
    return output


if __name__=='__main__':run()
