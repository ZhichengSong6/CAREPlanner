"""Passive process-identity evidence for separately prefixed planning nodes."""
import argparse,time
from round26_common import *

def run(tag):
    folder=OUT/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text());seen={}
    while not(folder/'ladder_child_ended.json').exists():
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
                if str(prepared['folder'])not in cmd:continue
                status=dict(line.split(':',1)for line in(proc/'status').read_text().splitlines()if':'in line)
                tracer=int(status['TracerPid'])
                if tracer>0 and int(status['Tgid'])==int(proc.name):seen[proc.name]=dict(pid=int(proc.name),tracer_pid=tracer,cmdline=cmd,exe=str((proc/'exe').resolve()),wall_ns=time.time_ns())
            except(OSError,ValueError,KeyError):pass
        time.sleep(.5)
    save(folder/'planner_trace_processes.json',dict(actors=list(seen.values()),from_exec_by_private_launch_prefix=True))
if __name__=='__main__'and '--infrastructure-check'in __import__('sys').argv:
    from infrastructure_check31 import entry
    entry('planner_trace_observer29',__import__('sys').argv[1:]);raise SystemExit(0)
if __name__=='__main__':run(__import__('sys').argv[1])
