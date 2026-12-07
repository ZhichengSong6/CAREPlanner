"""Actual ROS CLI broken-pipe reproduction, no ROS master/Gazebo/arm."""
import subprocess,sys
from round26_common import *
from readiness_pipe import install,HOOK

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
    # Force the allowed scheduler interleaving between print(text) and its
    # final newline. The actual CLI's socket.error handler remains unchanged.
    def write(self,value):
        if value=='\n':time.sleep(.08)
        return os.write(1,value.encode())
    def flush(self):pass
sys.stdout=SplitPrint()
rosnode.rosnodemain(['rosnode','list'])
'''

def pipeline(mode,enabled):
    adapter=install();env=dict(os.environ,CARE_READINESS_DRAIN_PIPE=str(enabled).lower())
    writer=subprocess.Popen(['/usr/bin/python3','-u','-c',PRODUCER,mode],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
    reader=subprocess.Popen([str(adapter),'-q','^/probe_single_flight_gate$'],stdin=writer.stdout,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
    writer.stdout.close();out,err=reader.communicate(timeout=10);stderr=writer.communicate(timeout=10)[1]
    return dict(mode=mode,adapter_enabled=enabled,producer_rc=writer.returncode,consumer_rc=reader.returncode,
        pipefail_rc=reader.returncode or writer.returncode,stderr=stderr.decode(),stdout=out.decode())

def run():
    rows=[pipeline('present',False),pipeline('present',True),pipeline('absent',True),pipeline('rpc_error',True)]
    assert rows[0]['producer_rc']==1 and rows[0]['consumer_rc']==0 and 'Network communication failed'in rows[0]['stderr']
    assert rows[1]['producer_rc']==0 and rows[1]['consumer_rc']==0 and rows[1]['stdout']==''
    assert rows[2]['producer_rc']==0 and rows[2]['consumer_rc']==1
    assert rows[3]['producer_rc']==1 and rows[3]['consumer_rc']==1
    shim=install()
    log=TMP/'readiness_fixture_invocation.jsonl'
    if log.exists():log.unlink()
    r=subprocess.run([str(shim),'-q','^/probe_single_flight_gate$'],input=b'/probe_single_flight_gate\n',env=dict(os.environ,CARE_READINESS_DRAIN_PIPE='true',CARE_READINESS_DRAIN_LOG=str(log)))
    assert r.returncode==0 and json.loads(log.read_text())['grep_exit']==0
    for enabled in('true','false'):
        r=subprocess.run([str(shim),'-q','^/other$'],input=b'/other\n',env=dict(os.environ,CARE_READINESS_DRAIN_PIPE=enabled))
        assert r.returncode==0
    producer_file=TMP/'readiness_graph_cli.py';producer_file.write_text(PRODUCER)
    runtime=ROOT/'.runtime_tmp/c636ra002e2retry1/baseline/fixed/runtime'
    integrated=[]
    for mode,enabled in(('present',False),('present',True),('absent',True),('rpc_error',True)):
        command='source "$1/devel/setup.bash"; PATH=/usr/bin:/bin; declare -F grep >/dev/null || exit 99; set -o pipefail; /usr/bin/python3 -u "$2" "$3" | grep -q "^/probe_single_flight_gate$"'
        r=subprocess.run(['bash','--noprofile','--norc','-c',command,'fixture',str(runtime),str(producer_file),mode],env=dict(os.environ,CARE_READINESS_DRAIN_PIPE=str(enabled).lower(),CARE_READINESS_DRAIN_LOG=str(log)),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=15)
        expected=0 if mode=='present'and enabled else 1
        assert r.returncode==expected,(mode,enabled,r.returncode,r.stderr)
        integrated.append(dict(mode=mode,enabled=enabled,returncode=r.returncode,stderr=r.stderr.decode()))
    from audit_runtime import run as audit
    audit()
    save(OUT/'checks/readiness_pipe.json',dict(passed=True,helper_sha256=sha(Path(__file__).with_name('readiness_pipe.py')),actual_invocation_logging_checked=True,hook_sha256=hashlib.sha256(HOOK.encode()).hexdigest(),catkin_environment_integration_passed=True,catkin_cases=integrated,catkin_setup_sha256=sha(runtime/'devel/setup.bash'),rows=rows,shim=str(shim),shim_sha256=sha(shim),
        real_ROS_CLI_source_sha256=sha('/opt/ros/noetic/lib/python3/dist-packages/rosnode/__init__.py'),
        only_graph_response_stubbed=True,deterministic_stdout_split_schedule=True,no_master=True,no_Gazebo=True,no_motion=True,
        all_native_sources_binaries_unchanged=True,all_guard_timers_unchanged=True,no_query_retry=True,
        original_incident_errno_unavailable=True,scope='Reproduces exact logged symptom and fixes a proven pipefail membership-check race. Historical stderr alone cannot distinguish EPIPE from a genuine transient RPC failure.'))
    print('Readiness pipeline PASS: original false-negative reproduced; present accepted, absent/RPC-failure rejected; native sources unchanged',flush=True)

if __name__=='__main__':
    from host_control import paused_GEN
    with paused_GEN('Offline actual ROS CLI pipefail fixture, no task start'):
        with allocation('Read-only node-list membership correctness fixture'):run()
