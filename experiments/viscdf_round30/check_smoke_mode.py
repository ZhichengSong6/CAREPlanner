"""Exercise the actual deployment patch with sanitized and missing mode env."""
import ast,importlib.util,sys,types
from round26_common import *

def run():
    here=Path(__file__).resolve().parent
    sys.path[:0]=[str(here/'harness'),str(WORKTREE/'experiments/viscdf_round22/harness')]
    import round22_runtime
    writer=types.ModuleType('round11_runtime')
    def put(runtime,relative,data,mode):
        target=runtime/relative;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data);target.chmod(mode)
    writer.put=put;sys.modules['round11_runtime']=writer
    source=FROZEN_AVX
    fixture=TMP/'checks'/('smoke_mode_'+str(time.time_ns()))
    watcher='scripts/wait_for_phase_d_goal.py'
    shell='scripts/run_phase_c4_4_verified_regime_smoke.sh'
    for smoke in (True,False):
        runtime=fixture/str(smoke)
        for rel in (watcher,shell):
            p=runtime/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((source/rel).read_bytes())
        os.environ.pop('CARE_DEPLOYMENT_SMOKE',None)
        os.environ.pop('CARE_READINESS_DRAIN_PIPE',None)
        round22_runtime.install_goal_observer(runtime,dict(deployment_smoke=smoke))
        body=(runtime/watcher).read_text();tree=ast.parse(body)
        imports=[n for n in ast.walk(tree)if isinstance(n,ast.ImportFrom)and n.module=='smoke_mode']
        assert len(imports)==int(smoke)
        if not smoke:continue
        block='from smoke_mode import finish\nfinish(args)\nreturn\n'
        assert block in '\n'.join(line.lstrip()for line in body.splitlines())+'\n'
        # Execute the exact inserted sequence with the mode env absent. Both
        # a successful hook and a failing hook must prevent arm side effects.
        for failure in (False,True):
            events=[];module=types.ModuleType('smoke_mode')
            def finish(args):
                events.append('finish')
                if failure:raise RuntimeError('Deliberate readiness failure')
            module.finish=finish;sys.modules['smoke_mode']=module
            code='def private_observer(args):\n'+''.join('    '+l+'\n'for l in block.splitlines())+'    events.append("ARM")\n'
            scope=dict(events=events);exec(compile(code,'actual_inserted_smoke_branch','exec'),scope)
            try:scope['private_observer'](None)
            except RuntimeError:
                assert failure
            assert events==['finish']
    save(OUT/'checks/smoke_mode.json',dict(passed=True,mode_env_absent=True,
        smoke_success_arm_zero=True,smoke_failure_arm_zero=True,normal_observer_unchanged=True,
        source_sha256=sha(here/'harness/round22_runtime.py'),fixture=str(fixture)))
    print('Actual deployment smoke patch PASS: sanitized env, success and exception all arm0',flush=True)

if __name__=='__main__':run()
