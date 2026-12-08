"""Whole-launch syscall observation, scored only for identified planning PIDs."""
import argparse,ast,json,os,re,time
from pathlib import Path
from round26_common import OUT,save,sha

def planning(name):
    return any(k in name for k in('local_scp','local_sparse_scp','c4_4_verified','vbc_deadline','receding_horizon','optimized_trajectory','trajectory_execution','trajectory_vbc_selector','predicted_vbc','probe_single_flight'))

def capture(master,active_nodes,folder):
    if os.environ.get('CARE_FILE_OPEN_AUDIT')!='true':return
    from xmlrpc.client import ServerProxy
    rows=[]
    for name in active_nodes:
        if not planning(name):continue
        uri=master.lookupNode('/round27_file_audit',name)
        if uri[0]!=1:raise RuntimeError('Planning node disappeared before file audit')
        pid=ServerProxy(uri[2]).getPid('/round27_file_audit')[2];p=Path('/proc')/str(pid)
        tracer=int(next(s.split(':',1)[1]for s in(p/'status').read_text().splitlines()if s.startswith('TracerPid:')))
        if tracer<=0:raise RuntimeError('Planning node not traced from launch: '+name)
        rows.append(dict(node=name,pid=pid,tracer_pid=tracer,cwd=str((p/'cwd').resolve()),exe=str((p/'exe').resolve()),cmdline=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')))
    if not all(any(r['node']==name for r in rows)for name in('/local_sparse_scp_planner_node','/vbc_deadline_waypoint_rolling','/c4_4_verified_regime_manager')):raise RuntimeError('Critical planning role absent from file trace')
    save(Path(folder)/'file_open_actors.json',dict(wall_ns=time.time_ns(),rows=rows,complete_from_process_launch=True))

def review(tag):
    folder=OUT/'windows'/tag;actors=json.loads((folder/'file_open_actors.json').read_text())['rows'];traces={int(p.name.rsplit('.',1)[1]):p for p in(folder/'file_opens').glob('trace.*')if p.name.rsplit('.',1)[1].isdigit()}
    children={};texts={}
    for pid,p in traces.items():
        text=p.read_text(errors='replace');texts[pid]=text
        children[pid]=set()
        for line in text.splitlines():
            if re.search(r'(?:clone3?|fork|vfork)\(|<\.\.\. (?:clone3?|fork|vfork) resumed>',line):
                m=re.search(r'=\s*(\d+)(?:\s|$)',line)
                if m and int(m.group(1))>0:children[pid].add(int(m.group(1)))
    roots={r['pid']for r in actors};keep=set(roots)
    while True:
        nxt=keep|set().union(*(children.get(p,set())for p in keep))
        if nxt==keep:break
        keep=nxt
    missing=sorted(keep-set(traces));opened={};forbidden=[]
    for pid in sorted(keep&set(traces)):
        names=set()
        for line in texts[pid].splitlines():
            if not re.search(r'\b(open|openat|openat2|creat|stat|lstat|newfstatat|statx|access|faccessat|execve|readlink|chdir)\(',line):continue
            quoted=re.findall(r'"(?:\\.|[^"\\])*"',line)
            if not quoted:continue
            try:name=ast.literal_eval(quoted[0])
            except (ValueError,SyntaxError):continue
            if not isinstance(name,str):continue
            names.add(name)
            if name.endswith(('.world','.sdf'))or Path(name).name in('scenes.json','generated_scene_binding.json','generated_physical_poses.json','final_manifest.json','preregistration_GEN.json'):
                forbidden.append(dict(pid=pid,file=name,line=line))
        opened[str(pid)]=sorted(names)
    result=dict(qualified=bool(actors)and not missing and not forbidden,tag=tag,planning_nodes=actors,traced_planning_processes_and_threads=sorted(keep),missing_main_traces=missing,opened_or_queried_files=opened,forbidden=forbidden,trace_sources=[dict(file=str(traces[p]),sha256=sha(traces[p]))for p in sorted(keep&set(traces))],scope='strace -ff from the complete launcher exec; planning ROS PIDs attested before arm, including their cloned children/threads. Reports file queries conservatively, not just successful opens. Physics, Gazebo and passive scene recorders are outside planning role scope.')
    save(folder/'NOLEAK.json',result)
    if not result['qualified']:raise RuntimeError('Planning file-open audit failed: '+str(dict(missing=missing,forbidden=forbidden[:5])))
    print('NOLEAK PASS',len(actors),'planning nodes',len(keep),'processes/threads',flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');a=p.parse_args();review(a.tag)
