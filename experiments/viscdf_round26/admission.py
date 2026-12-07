"""Read-only next-window admission for the frozen relative repeat sequence."""
import sys
from round26_common import *

def check(index,after=False):
    registration=OUT/'windows/preregistration_REP.json';reg=json.loads(registration.read_text())
    if not 0<=index<len(reg['rows']):raise RuntimeError('Repeat index outside frozen order')
    matched=[]
    for p in(OUT/'windows').glob('*/prepared.json'):
        d=json.loads(p.read_text())
        if d['index']==index and d['environment'].get('CARE_ROUND25_REGISTRATION_FILE')==str(registration):
            cls=p.parent/'launch_classification.json'
            if cls.exists()and json.loads(cls.read_text())['category']=='formal':
                from facility_exclusion import excluded
                if not excluded(p.parent):matched.append(p.parent)
    if len(matched)>1:raise RuntimeError('Multiple valid results for one registered identity')
    if matched:
        folder=matched[0];r=json.loads((folder/'result.json').read_text())
        q=json.loads((folder/'record_qualification.json').read_text())
        if not r['safety_pass']or not q['qualified']:raise RuntimeError('Prior valid window failed qualification; no retry')
        if not r['reached']:
            cause=OUT/'failure_causes'/(folder.name+'.json')
            if not cause.exists()or not json.loads(cause.read_text()).get('checked'):
                raise RuntimeError('Pending checked attribution; stop before next task')
        if not(folder/'paper_retirement.json').exists():
            from retain_record_anomaly import verify
            verify(folder)
        print('Completed registered repeat',index,folder.name,flush=True)
        return 0 if after else 20
    if after:raise RuntimeError('Task ended without a finalized formal result; explicit facility review required')
    if(OUT/'online_stop.json').exists():raise RuntimeError('Global stop retained')
    maintenance=OUT/'HOST/maintenance.json'
    if maintenance.exists()and json.loads(maintenance.read_text()).get('active'):
        print('Between-window maintenance: hold before launcher',flush=True);return 40
    ready=R25/'GEN/final_manifest.json'
    if ready.exists():
        data=json.loads(ready.read_text())
        gen_completed=[]
        for p in(OUT/'windows').glob('*/result.json'):
            r=json.loads(p.read_text())
            if r.get('generated_scene_index')is not None:
                prepared=json.loads((p.parent/'prepared.json').read_text())
                row=json.loads(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text())['rows'][prepared['index']]
                if not row.get('rehearsal'):gen_completed.append(r)
        if len(data.get('scenes',[]))==40 and len(gen_completed)<10:
            print('GEN40 ready: stop REP, fix/load/post scene list and prioritize R-GEN/development10',flush=True)
            return 30
    from launch_evidence import counts
    from start_gate import check as gate
    used=counts();decision=gate(reg['rows'][index]['report_stack'],first=used['formal']==0)
    if used['pending']or used['formal']>=92 or used['non_motion']>=10 or not decision['allowed']:
        raise RuntimeError('Next task preflight stopped before launcher: '+str(decision['reasons']))
    return 0

if __name__=='__main__':sys.exit(check(int(sys.argv[1]),after='--after'in sys.argv))

