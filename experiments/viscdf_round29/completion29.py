"""Recognize a completed native window despite one post-print optional-key bug."""
from round26_common import *

def reconcile(tag):
    folder=OUT/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text());private=Path(prepared['folder']);native=private/'baseline/runs'/(tag+'.json')
    if not native.exists():return False
    r=json.loads(native.read_text());v=r.get('result',{});log=private/'supervisor.log';text=log.read_text(errors='replace')if log.exists()else''
    clock=OUT/'windows/timing'/tag/'task_clock.json'
    good=(r.get('status')=='COMPLETE'and v.get('runner_rc')==0 and not v.get('cleanup',{}).get('remaining',['unknown'])and v.get('benchmark_window',{}).get('valid')is True
          and text.rstrip().endswith("KeyError: 'strict_success'")and "record['result']['strict_success']"in text and clock.exists())
    if not good:return False
    timing=json.loads(clock.read_text())
    if abs(timing['elapsed_sim_s']-60)>.02:return False
    save(OUT/'aux_deviations'/(tag+'.json'),dict(tag=tag,kind='post_completion_optional_summary_print_key',source_native_run=str(native),source_native_sha256=sha(native),source_supervisor_log=str(log),source_supervisor_sha256=sha(log),completed_native_rc=0,declared_window_valid=True,elapsed_sim_s=timing['elapsed_sim_s'],outcome_retained=True,experiment_retry=False,exclude_window=False,independent_safety_and_LOG_still_required=True,raw_error_preserved=True,wall_ns=time.time_ns()))
    print('POSTPRINT_ERROR_RECONCILED',tag,'native complete; independent review still required',flush=True);return True
if __name__=='__main__':
    if not reconcile(__import__('sys').argv[1]):raise SystemExit(1)
