"""Matched sequential OFF/ON timing, isolated private ROS master, no Gazebo."""
import json
import os
import socket
import subprocess
import time
from xmlrpc.client import ServerProxy
import numpy as np
from common import OUT,TMP,sha,save,SWITCHES
from exclusive_compute import allocation

def run():
    folder=OUT/'DA'/('logging_overhead_'+str(time.time_ns()));folder.mkdir(parents=True,exist_ok=False)
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    env=dict(os.environ,ROS_MASTER_URI=f'http://127.0.0.1:{port}',ROS_IP='127.0.0.1',
        ROS_LOG_DIR=str(folder/'roslog'),CARE_MAP_USE_AUDIT_DIR=str(folder),CARE_COMMAND_AUDIT_DIR=str(folder))
    env.pop('ROS_HOSTNAME',None)
    for key in SWITCHES:env[key]='false'
    binary=TMP/'logging_overhead'
    with allocation('logging overhead'):
        log=(folder/'master.log').open('wb');master=subprocess.Popen(['roscore','-p',str(port)],env=env,stdout=log,stderr=log,start_new_session=True)
        try:
            deadline=time.monotonic()+15
            while True:
                try:
                    if ServerProxy(env['ROS_MASTER_URI']).getPid('/overhead')[0]==1:break
                except OSError:pass
                if time.monotonic()>deadline:raise RuntimeError('Private ROS master did not start')
                time.sleep(.05)
            rows=[]
            for mode in ('off','on'):
                child_env=dict(env,CARE_COMMAND_AUDIT_LOG=str(mode=='on').lower(),CARE_MAP_USE_AUDIT_LOG=str(mode=='on').lower())
                output=folder/(mode+'.csv')
                subprocess.run([str(binary),mode,str(output),'1000'],env=child_env,check=True,timeout=60)
                data=np.genfromtxt(output,delimiter=',',names=True)
                rows.append(dict(mode=mode,n=len(data),tracker_ns={f'p{p}':float(np.percentile(data['tracker_ns'],p)) for p in (50,99)},
                    signoff_receipt_ns={f'p{p}':float(np.percentile(data['map_receipt_ns'],p)) for p in (50,99)}))
            delta={key:{p:rows[1][key][p]-rows[0][key][p] for p in ('p50','p99')} for key in ('tracker_ns','signoff_receipt_ns')}
            old=json.loads((OUT/'replay/limiter_logging/assessment.json').read_text())
            result=dict(passed=True,rows=rows,added_ns=delta,limiter_added_ns=old['logging_extra_ns'],
                binary_sha256=sha(binary),signoff_points_per_response=1000,
                scope='10000 production tracker publish calls and 10000 exact map-receipt calls per mode after500 warmup. Sequential isolated processes; quantile differences, not whole RPC latency. Signoff cost scales with actual query size; SAN will measure live cycle time.',
                MPC_included=False,task_starts=0,Gazebo_starts=0)
            save(folder/'assessment.json',result)
            save(OUT/'DA/logging_overhead.json',dict(result,raw_directory=str(folder)))
            print(json.dumps(dict(rows=rows,added_ns=delta,limiter_added_ns=old['logging_extra_ns']),indent=2))
        finally:
            import signal
            os.killpg(master.pid,signal.SIGTERM)
            try:master.wait(timeout=8)
            except subprocess.TimeoutExpired:os.killpg(master.pid,signal.SIGKILL);master.wait()
            log.close()

if __name__=='__main__':run()
