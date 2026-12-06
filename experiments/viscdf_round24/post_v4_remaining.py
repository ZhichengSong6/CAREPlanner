"""Serial independent work after V4. Never arms a task or fits a model.

The second supported M failure closes P3. Facilities failures remain explicit
for review; no failed attempt is silently retried or removed from a denominator.
"""
import json,os,subprocess,sys,time
from round24_common import *

def run():
    receipt=OUT/'host_allocations/post_V4_remaining.json';state=dict(active=True,started_wall_ns=time.time_ns(),completed=[],task_windows_started=0,model_coefficients_changed=False)
    def phase(name):
        state.update(phase=name,updated_wall_ns=time.time_ns());save(receipt,state);print('POST V4',name,flush=True)
    def step(script,*args,env=None):
        phase(script);subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(script)),*map(str,args)],cwd=WORKTREE,env=dict(os.environ,**(env or{})),check=True)
        state['completed'].append(script);save(receipt,state)
    try:
        phase('wait for complete independent V4 workflow')
        while True:
            p=OUT/'TB2/V4/workflow.json'
            if p.exists():
                v=json.loads(p.read_text())
                if not v['active']:break
            time.sleep(5)
        if v.get('error'):raise RuntimeError('V4 workflow facilities/implementation failure requires review: '+v['error'])
        m_passed=v['M_qualified'];state['fresh_V4_M_passed']=m_passed
        with allocation('Preserve original M counterfactual outputs before corrected reanalysis'):
            old=OUT/'CF_M_final';backup=OUT/'CF_M_before_M_correction'
            if not backup.exists():
                old.rename(backup)
                for name in ['CF_tables_final.json','CF_raw_vs_tube.json']:
                    p=OUT/name
                    if p.exists():p.rename(backup/name)
                save(backup/'archive_mapping.json',dict(original_prefix=str(old),archive_prefix=str(backup),old_M_sha256=sha(OUT/'TB2/pre_M_correction/TB2/e_M.json'),current_M_sha256=sha(OUT/'TB2/e_M.json'),lossless_directory_rename=True))
        step('cf_monitor.py',env=dict(CARE_CF_FINAL_M_READER='true'))
        step('cf_report_tables.py',env=dict(CARE_CF_FINAL_M_READER='true'))
        step('equivalent_margins.py')
        step('archive_pre16_text.py')
        modes=[]
        for p in sorted((OUT/'CF_M_final').glob('*/result.json')):
            value=json.loads(p.read_text())
            for row in value['modes']:modes.append(dict(tag=value['tag'],**row))
        save(OUT/'CF_raw_vs_tube.json',dict(rows=modes,all_nominal_geometric_sweeps_pass_h=all(r['raw_below_h_fraction_interval']==[0.,0.]for r in modes),current_M_sha256=sha(OUT/'TB2/e_M.json'),current_model_qualified=m_passed,interpretation='An error-tube lower bound below h is an uncertified stopping state, not proof of physical intrusion. Geometric sweeps and uncertainty tubes are reported separately.'))
        if m_passed:
            try:step('run_s2_batches.py','--minimum',1000,'--batch',20)
            except subprocess.CalledProcessError:
                p=OUT/'P3/S2/boundary/result.json';result=json.loads(p.read_text())if p.exists()else{}
                if not result.get('material_counterexamples'):raise
                phase('Second supported M failure: close P3; no further coefficient correction')
                state['second_supported_M_failure']=True;m_passed=False
                old=OUT/'qualification/TB2_M.json';save(OUT/'TB2/V4/qualification_before_additional_failure.json',json.loads(old.read_text()))
                save(old,dict(qualified=False,cohort='V4',reason='Additional exact-production boundary material counterexample after the one allowed M correction',evidence_sha256=sha(p),further_M_correction_allowed=False))
            if m_passed:
                step('s2_danger_production.py','--attempts',80)
                if json.loads((OUT/'P3/S2/danger/result.json').read_text())['valid']<50:raise RuntimeError('Danger enrollment requires review before extending attempts')
                step('run_s3_batches.py','--limit',1000,'--batch',20,'--hot','--smoothing')
                step('s3_event_supplement.py');step('s1_production.py');step('s4_bad_build.py');step('qualify_p3.py')
        else:state['P3_skipped_for_failed_M']=True
        if not m_passed:
            step('generate_scenes.py');step('check_scene_loading.py')
        state.update(qualified=True,phase='P3 physical gates complete; run authorized rehearsals/windows before P4 GEN'if m_passed else'Failed-model branch offline work complete',P3_physically_qualified=m_passed,GEN_deferred_until_after_P3_tasks=bool(m_passed))
    except BaseException as exc:
        state.update(qualified=False,error=repr(exc));raise
    finally:
        state.update(active=False,ended_wall_ns=time.time_ns());save(receipt,state)

if __name__=='__main__':run()
