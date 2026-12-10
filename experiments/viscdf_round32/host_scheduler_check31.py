"""Replay real prearm census; strict scheduler ancestry must not admit siblings."""
import copy
from common31 import *
def run():
    from host_monitor import owned_schedulers,descendants
    tag='c641prf1019e1';p=OUT/'windows'/tag/'diagnostic_abort.json'
    if not p.exists():p=OUT/'windows'/tag/'diagnostic_abort_retained.json'
    v=json.loads(p.read_text())['evidence'];rows=v['permitted_foreground_processes']+v['foreign_computation'];owner=v['owner_pid'];phase=v['foreign_computation'][0]
    reviewed={r['file']:r['sha256']for r in json.loads((OUT/'DA/runtime_review.json').read_text())['rows']}
    accepted=owned_schedulers(rows,owner,reviewed);assert accepted=={phase['pid']}
    negatives=0
    for mutation in('wrong_parent','wrong_phase','wrong_index','unreviewed_SHA','same_name_elsewhere'):
        r=copy.deepcopy(rows);review=copy.deepcopy(reviewed);target=next(x for x in r if x['pid']==phase['pid'])
        if mutation=='wrong_parent':target['pid']+=123
        elif mutation=='wrong_phase':target['cmdline']=target['cmdline'].replace('prime-rehearsal','prime-dev')
        elif mutation=='wrong_index':target['cmdline']+=' --index 1'
        elif mutation=='unreviewed_SHA':review['f1_phase31.py']='0'*64
        else:target['cmdline']=target['cmdline'].replace(str(WORKTREE/'experiments/viscdf_round32'),str(TMP/'spoof'))
        assert not owned_schedulers(r,owner,review),mutation;negatives+=1
    sibling=dict(phase,pid=phase['pid']+999,ppid=phase['pid'],cmdline=str(SYSTEM_PYTHON)+' '+str(WORKTREE/'experiments/viscdf_round32/devb31.py')+' generate --slot 3 --ordinal 1')
    extended=rows+[sibling];trusted=owned_schedulers(extended,owner,reviewed);normal=descendants(extended,{owner})
    assert sibling['pid']not in trusted and sibling['pid']not in normal
    assert trusted==accepted;negatives+=1
    value=dict(qualified=True,cwd=os.getcwd(),wall_ns=time.time_ns(),source_sha256=sha(__file__),host_monitor_sha256=sha(Path(__file__).with_name('host_monitor.py')),phase_sha256=reviewed['f1_phase31.py'],actual_failed_census_sha256=sha(p),accepted_exact_waiting_ancestor_PID=phase['pid'],negative_cases=negatives,siblings_not_exempted=True,no_actual_census_rewritten=True,no_simulation=True)
    label='project'if os.getcwd()==str(ROOT)else'worktree';assert os.getcwd()in(str(ROOT),str(WORKTREE));save(OUT/'F1prime/checks'/('host_scheduler_'+label+'.json'),value);print('HOST_SCHEDULER_ACTUAL_REPLAY_PASS',os.getcwd(),negatives,flush=True)
if __name__=='__main__':run()
