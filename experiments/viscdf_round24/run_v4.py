"""Finish the one authorized correction's new validation; no task windows.

A failure never causes another parameter fit. Raw physical evidence remains.
"""
import json,subprocess,sys,time
from round24_common import *

def run():
    receipt=OUT/'TB2/V4/workflow.json';state=dict(active=True,started_wall_ns=time.time_ns(),completed=[],M_correction_sha256=sha(OUT/'TB2/M_correction_once.json'))
    def step(script,*args,python='/usr/bin/python3'):
        state.update(phase=script,updated_wall_ns=time.time_ns());save(receipt,state)
        print('V4 NEXT',script,*args,flush=True)
        subprocess.run([python,'-u',str(Path(__file__).with_name(script)),*args],cwd=WORKTREE,check=True)
        state['completed'].append(script);save(receipt,state)
    try:
        state['phase']='wait for fixed fresh design';save(receipt,state)
        while not(OUT/'TB2/V4/design.json').exists():time.sleep(5)
        # The generator atomically publishes this final design before releasing
        # its exclusive lease. Wait for that release without spawning Gazebo.
        while True:
            try:
                with allocation('V4 design-to-validation handoff'):pass
                break
            except BlockingIOError:time.sleep(1)
        step('check_validation_stimulus.py','V4');step('enroll_validation_platform.py','V4')
        step('collect_validation.py','V4')
        step('assess_validation.py','V4',python='/home/zhicheng/miniconda3/envs/ncdf_l4c/bin/python')
        assessment=json.loads((OUT/'TB2/V4/assessment.json').read_text())
        state.update(M_qualified=assessment['qualified'],second_M_correction_allowed=False)
        if assessment['qualified']:
            step('qualify_m_reader.py','--cohort','V4');step('qualify_m_reader.py','--cohort','V4','--pending21')
            step('freeze_p3.py');step('s2_v3_distance.py','--cohort','V4')
        step('compress_old_trial_streams.py','--apply','--fresh-V4')
        state.update(qualified=assessment['qualified'],phase='new validation and retained evidence complete; task gates still closed')
    except BaseException as exc:
        state.update(qualified=False,error=repr(exc));raise
    finally:
        state.update(active=False,ended_wall_ns=time.time_ns());save(receipt,state)

if __name__=='__main__':run()
