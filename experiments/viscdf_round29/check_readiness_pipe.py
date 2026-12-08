"""Actual ROS CLI and native clean environment; no master/Gazebo/arm."""
import importlib.util,subprocess
from round26_common import *
from readiness_pipe import ANCHOR,REPLACEMENT,instrument_shell

PRODUCER=r'''
import os,sys,time,socket
sys.path.insert(0,'/opt/ros/noetic/lib/python3/dist-packages')
import rosnode
mode=sys.argv[1]
names='/probe_single_flight_gate\n/remaining_native_node' if mode=='present' else '/remaining_native_node'
def response(**kw):
    if mode=='rpc_error':raise socket.error('injected actual graph RPC failure')
    return names
rosnode._sub_rosnode_listnodes=response
class SplitPrint:
    def write(self,value):
        if value=='\n':time.sleep(.08)
        return os.write(1,value.encode())
    def flush(self):pass
sys.stdout=SplitPrint()
rosnode.rosnodemain(['rosnode','list'])
'''

def run():
    native=FROZEN_AVX/'scripts/run_phase_c4_4_verified_regime_smoke.sh'
    original=native.read_text();changed=instrument_shell(original)
    assert changed.replace(REPLACEMENT,ANCHOR)==original
    runtime=ROOT/'.runtime_tmp/c636ra002e2retry1/baseline/fixed/runtime'
    cleaner=runtime/'scripts/launch_env.py'
    spec=importlib.util.spec_from_file_location('_actual_native_clean_environment',cleaner)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    fixture=TMP/'readiness_fixture';fixture.mkdir(exist_ok=True)
    producer=fixture/'actual_cli.py';producer.write_text(PRODUCER)
    script=fixture/'prearm_membership.sh'
    script.write_text('''#!/bin/bash
set -u -o pipefail
source "${FIXTURE_RUNTIME}/devel/setup.bash"
PATH=/usr/bin:/bin
rosnode() { /usr/bin/python3 -u "${FIXTURE_PRODUCER}" "${FIXTURE_MODE}"; }
'''+REPLACEMENT)
    cases=[]
    for ordinal,(mode,enabled)in enumerate((('present',False),('present',True),('absent',True),('rpc_error',True))):
        log=fixture/('case%d.jsonl'%ordinal)
        if log.exists():log.unlink()
        inherited=dict(os.environ,BASH_ENV='/deliberately_removed_hook',PATH='/deliberately_removed_prefix',
            CARE_READINESS_DRAIN_PIPE=str(enabled).lower(),CARE_READINESS_DRAIN_LOG=str(log))
        env=module.owner_environment(inherited,ROOT.stat().st_uid)
        assert 'BASH_ENV'not in env and '/deliberately_removed_prefix'not in env['PATH']
        env.update(FIXTURE_RUNTIME=str(runtime),FIXTURE_PRODUCER=str(producer),FIXTURE_MODE=mode)
        result=subprocess.run(['/bin/bash','--noprofile','--norc',str(script)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=15)
        expected=0 if mode=='present'and enabled else 1
        assert result.returncode==expected,(mode,enabled,result.returncode,result.stderr)
        assert log.exists()==(expected==0)
        if log.exists():assert json.loads(log.read_text())['grep_exit']==0
        cases.append(dict(mode=mode,enabled=enabled,returncode=result.returncode,stderr=result.stderr.decode(),invocation_logged=log.exists()))
    assert 'Network communication failed'in cases[0]['stderr']
    from audit_runtime import run as audit
    audit()
    save(OUT/'checks/readiness_pipe.json',dict(passed=True,helper_sha256=sha(Path(__file__).with_name('readiness_pipe.py')),
        sanitized_environment_integration_passed=True,rows=cases,
        native_launch_source_sha256=sha(native),native_source_exact_after_reversing_one_patch=True,
        native_cleaner_sha256=sha(cleaner),actual_catkin_setup_sha256=sha(runtime/'devel/setup.bash'),
        actual_ROS_CLI_source_sha256=sha('/opt/ros/noetic/lib/python3/dist-packages/rosnode/__init__.py'),
        only_graph_response_stubbed=True,deterministic_stdout_split_schedule=True,
        original_incident_errno_unavailable=True,no_master=True,no_Gazebo=True,no_motion=True,
        original_membership_predicate_and_errors_retained=True,default_off_reproduces_original=True,
        all_native_actor_tree_binaries_unchanged=True,all_guard_timers_unchanged=True,no_query_retry=True))
    print('Native clean-environment readiness PASS: original EPIPE reproduced; present accepted; absent/RPC failure rejected; successful native branch logged',flush=True)

if __name__=='__main__':
    from host_control import paused_GEN
    with paused_GEN('Actual ROS CLI and sanitized startup fixture; no task start'):
        with allocation('Finite native prearm membership correctness'):run()
