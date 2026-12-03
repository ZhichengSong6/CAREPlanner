"""Retire only closed, reported large map streams unused by the R20 plan."""
import argparse,shutil
from pathlib import Path
from round20_protocol import stage,enabled
from run_round8_regression import STUDY,load,save,digest
from project_storage_budget import record

KEEP={'c629ewlv2c014e1'}|{'c629wlv2014e'+str(i) for i in (1,2,3)}|{'c629exg014e'+str(i) for i in (1,2,3)}

def run(root):
    enabled('CARE_ROUND20_RETIRE_REPORTED_MAPS');out=stage(root)/'disk';out.mkdir(exist_ok=True)
    before=record(root,label='round20_before_closed_map_retirement');items=[]
    previous=root/STUDY/'612_round19';close=load(previous/'final/closeout.json')
    if not close['inline_report_prepared']:raise ValueError('Prior inline report not prepared')
    # The user has now received and quoted that report in the R20 instruction.
    close.update(report_delivered=True,report_delivery_evidence='Round20 user message explicitly quotes R19 outcomes')
    save(previous/'final/closeout.json',close)
    for number in (18,19):
        directory=root/STUDY/('612_round'+str(number))/'snapshots'
        for folder in sorted(directory.iterdir()):
            if not folder.is_dir() or folder.name in KEEP:continue
            files=[dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=digest(p)) for p in folder.rglob('*') if p.is_file() and not p.is_symlink()]
            items.append(dict(folder=str(folder.relative_to(root)),files=files,
                reason='Closed reported large full-map stream unused by R20; all C/V1-V3/XG1-XG3 streams protected; numerical braking originals and native result ZIPs untouched',
                irreversible=True,new_archive=False,relocation=False))
            save(out/'closed_map_retirement.json',dict(before=before,items=items))
            shutil.rmtree(folder)
            manifest=root/STUDY/('612_round'+str(number))/'retained'/folder.name/'manifest.json'
            if manifest.exists():
                old=load(manifest);old.update(report_delivered=True,post_report_full_map_retirement=str(out/'closed_map_retirement.json'),
                    full_map_stream_preserved=False,native_and_minimal_ZIPs_unchanged=True);save(manifest,old)
    result=record(root,label='round20_after_closed_map_retirement');save(out/'closed_map_retirement_result.json',result)
    print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
