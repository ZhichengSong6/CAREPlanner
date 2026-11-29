"""Seal paired-envelope training and enrollment before retrospective and new-physics challenges."""
import argparse
from datetime import datetime,timezone
from pathlib import Path

from brake_start_trials import MODEL,STUDY,read
from calibrate_tracking_envelope import save_json,sha
from round9_physical_sources import W
from measured_reference_margin import MeasuredReferenceMargin
from unified_margin import JOINTS,LINKS


def freeze(d):
    inputs=dict(model_sha256=sha(d/'measured_reference_envelope.json'),split_sha256=sha(d/'split.json'),
                prospective_design_sha256=sha(d/'prospective_planned_hold/design.json'),
                training_witnesses_sha256=sha(d/'training_witnesses.json'),
                fitter_sha256=sha(Path(__file__).with_name('fit_measured_reference_envelope.py')),
                source_measurer_sha256=sha(Path(__file__).with_name('round9_physical_sources.py')),
                material_geometry_sha256=sha(Path(__file__).with_name('audit_g2_material.py')),
                material_checker_sha256=sha(Path(__file__).with_name('check_paired_material.py')))
    target=d/'freeze.json'
    if target.exists():
        if read(target)['inputs']!=inputs:raise ValueError('Attempt to change the frozen candidate or partition')
        return
    if any((d/'prospective_planned_hold/trials').glob('*.json')) or (d/'validate_material.json').exists() or (d/'validate_components.json').exists():
        raise ValueError('Candidate must be sealed before reading the held-out scores')
    split=read(d/'split.json');registry=read(d/'prospective_planned_hold/design.json');trained=read(d/'measured_reference_envelope.json')
    if (len(split['training'])!=1081 or len(split['independent_h2'])!=183 or len(registry['rows'])<100
            or split['prospective_design_sha256']!=inputs['prospective_design_sha256'] or trained['fit_trials']!=1081):
        raise ValueError('Incomplete training or independent enrollment')
    model=MeasuredReferenceMargin.load(d/'measured_reference_envelope.json',W/MODEL,JOINTS)
    save_json(target,dict(utc=datetime.now(timezone.utc).isoformat(),inputs=inputs,fit_count=1081,prior_holdouts=183,
                          new_holdouts=len(registry['rows']),research_only=True,static_m={l:model.at_speed(l,0.,0.)._asdict() for l in LINKS},
                          supported_pairs={l:len(model.rows[l][2]) for l in LINKS}))
    print(inputs['model_sha256'],flush=True)


def verify_prospective_collection(d,cohort):
    folder=d/cohort
    if cohort!='prospective_planned_hold' or not (d/'freeze.json').is_file():
        raise ValueError('Unregistered prospective paired-envelope collection')
    inputs=read(d/'freeze.json')['inputs']
    for key,filename in [('model_sha256','measured_reference_envelope.json'),('split_sha256','split.json'),
                         ('prospective_design_sha256',cohort+'/design.json')]:
        if inputs[key]!=sha(d/filename):raise ValueError('Prospective design, partition or candidate changed')
    receipt=d/'prospective_pre_exposure.json'
    if receipt.exists():
        if read(receipt)['inputs']!=inputs:raise ValueError('Changed the independent challenge while collecting')
    else:
        if any((folder/'trials').glob('*.json')):raise ValueError('First source predates the signed pre-exposure receipt')
        save_json(receipt,dict(utc=datetime.now(timezone.utc).isoformat(),inputs=inputs,prior_physical_trials=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True)
    root=p.parse_args().workspace.resolve();freeze(root/STUDY/'612_round9/i5')
