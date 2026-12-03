"""All-role near-zero adversary comparison, with sampled and enclosed values separate."""
import argparse
from pathlib import Path
import numpy as np
from round20_protocol import stage,W,R1_SHA
from round20_rt import joint_parts
from run_round8_regression import load,save,digest
from brake_start_envelope import PHYSICS

def run(root):
    out=stage(root);model=load(W/'src/care_confidence_map/config/brake_start_envelope_r1.json');design=load(out/'rt/adversarial/design.json');rows=[]
    for file in sorted((out/'r1/features/R20_adversarial').glob('*.json')):
        f=load(file);d=design['rows'][f['index']]
        if not f['valid']:rows.append(dict(index=f['index'],valid=False,error=f['error']));continue
        faults=[]
        for kind,key in [('e','tracking_cells'),('s','physical_phase_cells'),('role','role_cells')]:
            for c in f[key]:
                tab=model['links'][c['link']];b=c['bin'];allowed=tab['e_m'][b] if kind=='e' else tab['s_m'][b]
                if kind=='role' and not c['source'].startswith('measured_header/'):allowed+=tab['e_m'][b]
                value=c['proved_material_upper_m'] if kind=='role' else c['upper_m']
                if value>allowed+1e-10:faults.append(dict(kind=kind,link=c['link'],bin=b,value_m=value,allowed_m=allowed))
        link=d['target_link'];eligible=[c for c in f['role_cells'] if c['link']==link and c['bin']<=1]
        if not eligible:raise ValueError('No near-zero legal source: '+str(f['index']))
        winner=max(eligible,key=lambda c:c['observed_material_lower_m']);b=winner['bin'];tab=model['links'][link]
        raw=joint_parts(tab['lever_m'],model['speed_upper_mps'][b],model['guard']['latency_s'])
        rows.append(dict(index=f['index'],target_link=link,valid=True,bin=b,source_speed_upper_mps=model['speed_upper_mps'][b],
            trigger_speed_mps=f['actual_trigger_speed_mps'][link],source=winner['source'],
            measured_sample_max_lower_m=winner['observed_material_lower_m'],material_enclosure_upper_m=winner['proved_material_upper_m'],
            R1_s_m=tab['s_m'][b],ratio_to_R1=winner['observed_material_lower_m']/tab['s_m'][b],
            ratio_to_raw_joint_box=winner['observed_material_lower_m']/raw['sum_m'],all_role_R1_pass=not faults,violations=faults))
    sessions=[]
    for folder in sorted((out/'rt/adversarial/sessions').iterdir()):
        path=folder/'physics.bin';n=path.stat().st_size//PHYSICS.itemsize;a=np.memmap(path,mode='r',dtype=PHYSICS,shape=(n,))
        sessions.append(dict(session=folder.name,physics_frames=n,moving_contact_frames=int(np.count_nonzero(a['contacts']))))
    summary=dict(trials=len(rows),valid=sum(r['valid'] for r in rows),passed=sum(r.get('all_role_R1_pass',False) for r in rows),
        per_target_link={l:sum(r.get('target_link')==l for r in rows) for l in model['links']},rows=rows,sessions=sessions,
        worst_ratio_to_R1=max(rows,key=lambda r:r.get('ratio_to_R1',-1)),worst_ratio_to_joint_box=max(rows,key=lambda r:r.get('ratio_to_raw_joint_box',-1)),
        source_phase_window_s=.05,near_zero_is_source_speed_not_trigger_speed=True,R1_sha256=R1_SHA,
        source_scope='All native recorded1ms phases and measured/signed/issued/issued_brake I1 origins; role-cell lower maximum is sampled, upper is conservative material enclosure')
    save(out/'rt/adversarial/assessment.json',summary);print('R20 adversary',summary['passed'],'/',len(rows),'contacts',sum(s['moving_contact_frames'] for s in sessions),flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
