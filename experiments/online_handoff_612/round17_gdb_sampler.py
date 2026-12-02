#!/usr/bin/python3
"""Parent-debugger fallback when perf is absent; only a separate diagnostic short run."""
import json,os,queue,re,signal,subprocess,sys,threading,time
from pathlib import Path


def main():
    if os.getenv('CARE_GAZEBO_PROFILE_SETUP_DONE')!='true':
        os.environ['CARE_GAZEBO_PROFILE_SETUP_DONE']='true'
        command=('task_profile_master="${GAZEBO_MASTER_URI:-}"; task_profile_db="${GAZEBO_MODEL_DATABASE_URI:-}"; '
                 'source /usr/share/gazebo/setup.sh; '
                 'export GAZEBO_MASTER_URI="$task_profile_master" GAZEBO_MODEL_DATABASE_URI="$task_profile_db"; exec "$@"')
        os.execv('/bin/bash',['/bin/bash','-c',command,'round17_gazebo_setup','/usr/bin/python3',str(Path(__file__).resolve()),*sys.argv[1:]])
    arguments=list(sys.argv[1:])
    ros=[a for a in arguments if a.startswith('__') and ':=' in a]
    arguments=[a for a in arguments if a not in ros]
    for plugin in ('libgazebo_ros_paths_plugin.so','libgazebo_ros_api_plugin.so'):
        if not any(plugin in a for a in arguments):arguments.extend(['-s','/opt/ros/noetic/lib/'+plugin])
    arguments.extend(ros)
    if os.getenv('CARE_GAZEBO_STACK_PROFILE')!='true':os.execv('/usr/bin/gzserver',['gzserver',*arguments])
    out=Path(os.environ['CARE_GAZEBO_STACK_DIRECTORY']);out.mkdir(parents=True,exist_ok=True)
    log=(out/'gdb_mi.log').open('w');answers={};condition=threading.Condition();stopped=threading.Event();pid=[None];ended=threading.Event();token=[0]
    debugger=subprocess.Popen(['gdb','--quiet','--interpreter=mi2','--args','/usr/bin/gzserver',*arguments],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    def reader():
        for line in debugger.stdout:
            log.write(line);log.flush()
            match=re.search(r'=thread-group-started,.*pid="(\d+)"',line)
            if match:pid[0]=int(match.group(1))
            match=re.match(r'(\d+)\^(.*)',line)
            if match:
                with condition:answers[int(match.group(1))]=match.group(2);condition.notify_all()
            if line.startswith('*stopped'):stopped.set()
        ended.set()
    threading.Thread(target=reader,daemon=True).start()
    def command(text,timeout=10.):
        token[0]+=1;n=token[0];debugger.stdin.write(str(n)+text+'\n');debugger.stdin.flush();deadline=time.monotonic()+timeout
        with condition:
            while n not in answers and not ended.is_set():
                left=deadline-time.monotonic()
                if left<=0:raise RuntimeError('GDB command timeout: '+text)
                condition.wait(min(left,.1))
            result=answers.pop(n,'error,msg="debugger exited"')
        if result.startswith('error'):raise RuntimeError(result)
        return result
    def terminate(signum,frame):
        if pid[0]:
            try:os.kill(pid[0],signal.SIGTERM)
            except ProcessLookupError:pass
        try:debugger.terminate()
        except ProcessLookupError:pass
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,terminate)
    command('-gdb-set mi-async on');command('-gdb-set pagination off')
    try:command('-gdb-set debuginfod enabled off')
    except RuntimeError:pass  # Older GDB has no debuginfod client.
    command('-exec-run')
    result={'method':'Parent GDB asynchronous interrupt stack samples;10s wall window, separate diagnostic only. Head-frame wall/on-CPU-state samples are not perf CPU self-time measurements.','samples':[]}
    try:
        started=time.monotonic();arm=Path(os.environ['CARE_GAZEBO_PROFILE_ARM_LOG']);committed=Path(os.environ.get('OUT',str(arm.parent/'run')))/'committed_trajectory.csv'
        while not ended.is_set():
            if committed.exists():
                with committed.open() as stream:
                    count=sum(1 for line in stream if line[:1].isdigit())
                if count>=1:break
            if time.monotonic()-started>150:raise RuntimeError('No armed diagnostic task within150wall s')
            time.sleep(.2)
        if ended.is_set():raise RuntimeError('Inferior exited before the first task signature')
        time.sleep(1.)
        def cpu():
            values={}
            for p in Path('/proc/%d/task'%pid[0]).glob('*/stat'):
                try:
                    body=p.read_text().rpartition(') ')[2].split();values[int(p.parent.name)]=(int(body[11])+int(body[12]),body[0])
                except (FileNotFoundError,IndexError):pass
            return values
        first=cpu();time.sleep(1.);last=cpu();top=sorted(last,key=lambda t:last[t][0]-first.get(t,(0,''))[0],reverse=True)[:2]
        result.update(pid=pid[0],selected_tids=top,selection='Largest CPU tick increase during armed task1s')
        begin=time.monotonic();pauses=[];result.update(sample_begin_monotonic_ns=time.monotonic_ns(),sample_begin_wall_ns=time.time_ns())
        while time.monotonic()-begin<10 and not ended.is_set():
            states=cpu();pause=time.monotonic();stopped.clear();command('-exec-interrupt --all')
            if not stopped.wait(3):raise RuntimeError('Interrupt did not produce stopped event')
            threads=command('-thread-info');mapping={}
            for chunk in threads.split('{id=')[1:]:
                match=re.match(r'"(\d+)".*?target-id="[^"]*LWP (\d+)\)',chunk)
                if match:mapping[int(match.group(2))]=int(match.group(1))
                else:
                    match=re.match(r'"(\d+)".*?target-id="process (\d+)"',chunk)
                    if match:mapping[int(match.group(2))]=int(match.group(1))
            rows=[]
            for tid in top:
                if tid not in mapping:continue
                frames=command('-stack-list-frames --thread %d 0 9'%mapping[tid])
                functions=re.findall(r'func="((?:\\.|[^"\\])*)"',frames)
                rows.append(dict(tid=tid,state_before_interrupt=states.get(tid,(0,'?'))[1],
                    cpu_ticks=states.get(tid,(0,'?'))[0],functions=functions,raw=frames))
            command('-exec-continue --all');pauses.append(time.monotonic()-pause)
            result['samples'].append(dict(elapsed_wall_s=time.monotonic()-begin,threads=rows));time.sleep(.05)
        result.update(duration_wall_s=time.monotonic()-begin,debugger_pause_wall_s=sum(pauses),completed=len(result['samples'])>0)
    except Exception as exc:result.update(completed=False,error=repr(exc))
    finally:
        try:command('-target-detach')
        except Exception:
            try:command('-exec-continue --all')
            except Exception:pass
        (out/'samples.json').write_text(json.dumps(result,indent=2))
    # Leave the ordinary Gazebo lifetime to its ROS supervisor after detaching.
    while not ended.is_set() and pid[0] and Path('/proc/%d'%pid[0]).exists():time.sleep(.2)
    terminate(signal.SIGTERM,None);debugger.wait();log.close()

if __name__=='__main__':main()
