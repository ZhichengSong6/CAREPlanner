"""Immutable round24 task/mode order. Conditional AV-A/DEV choices are gated."""
import copy,json
from round24_common import *
REG=OUT/'windows/preregistration_c2.json'

def immutable(path,value):
    if Path(path).exists():
        if json.loads(Path(path).read_text())!=value:raise RuntimeError('Frozen registration changed '+str(path))
    else:save(path,value)

def register():
    tasks=json.loads((OUT/'tasks.json').read_text())
    # Verified frozen round22 F0 template supplies unchanged scene/seed/limits.
    template=json.loads((R22/'windows/preregistration.json').read_text())['rows'][9]
    av=[('002','baseline'),('015','nonblocking_box'),('025','baseline'),('022','baseline'),('019','baseline'),
        ('005','detour_box'),('005','nonblocking_box'),('007','nonblocking_box'),('015','detour_box')]
    plans=[]
    for mode in ('AV-N','AV-A'):
        for case,scene in av:plans.append((mode,mode,case,scene,False,1))
    for repeat in (1,2,3):
        for mode in ('F+M','F+'):plans.append((mode+'014',mode,'014','baseline',False,repeat))
    for case,scene in [('007','detour_box'),('015','nonblocking_box'),('002','baseline'),('010','baseline'),('006','baseline'),('005','baseline')]:
        plans.append(('DEV','WINNER',case,scene,False,1))
    for kind,mode in [('R-C','F0L'),('R-AVN','AV-N'),('R-AVA','AV-A'),('R-F+M','F+M'),('R-F+','F+')]:
        plans.append((kind,mode,'010','baseline',kind,1))
    rows=[]
    for index,(group,mode,case,scene,rehearsal,repeat) in enumerate(plans):
        row=copy.deepcopy(template)
        row.update(index=index,round=24,series='windows',stage='windows',kind='main',case=case,scene=scene,repeat=repeat,
            stack='Fplus' if mode in ('F+M','F+','WINNER') else 'F0L',report_stack=mode,
            report_group=group,group={'AV-N':'avn','AV-A':'ava','F+M014':'m014','F+014':'p014','DEV':'dev',
                'R-C':'rhc','R-AVN':'rhn','R-AVA':'rha','R-F+M':'rhm','R-F+':'rhp'}[group],
            rehearsal=rehearsal,model_payload_audit=rehearsal=='R-C',window_sim_s=60,seed=2026112620,
            runtime_build_dir=str(TMP/(mode+'_deploy')),native_record='native_'+mode+'_round24.json')
        rows.append(row)
    immutable(REG,dict(round=24,formal_start_limit=32,non_motion_start_limit=10,
        rehearsal_limit=10,required_rehearsals=['R-C','R-AVN','R-AVA','R-F+M','R-F+'],
        AVA_condition='AV-N has>=1fewer successes OR median time ratio>=1.3',
        DEV_winner='014 successes first, then median success time',rows=rows))
    return rows

if __name__=='__main__':register();print('Frozen30formal slots plus5required nonformal rehearsals; actual formal cap32')
