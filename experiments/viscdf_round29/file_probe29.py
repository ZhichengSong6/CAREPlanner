"""File/exec tracing on planning nodes only; Gazebo and supervisors untraced."""
import argparse,copy,re,subprocess,sys
from xml.etree import ElementTree as ET
from round26_common import *

def patch_private(prepared):
    folder=OUT/'windows'/prepared['tag'];runtime=Path(prepared['folder'])/'baseline/fixed/runtime'
    traces=folder/'file_opens';traces.mkdir(exist_ok=True);changes=[]
    from no_leak import planning
    for file in(runtime/'src/egocentric_arm_planner/launch').glob('*.launch'):
        original=file.read_text();tree=ET.fromstring(original);found=[]
        for node in tree.iter('node'):
            name=node.get('name','');kind=node.get('type','')
            if not planning(name+' '+kind):continue
            assert node.get('launch-prefix')is None,'Existing launch prefix must not be overwritten'
            key=re.sub('[^a-zA-Z0-9_]','_',name or kind)
            prefix='/usr/bin/strace --seccomp-bpf -ff -yy -qq -ttt -s 4096 -e trace=%file,execve -o '+str(traces/('trace_'+key))+' --'
            node.set('launch-prefix',prefix);found.append(dict(name=name,type=kind))
        if found:
            restored=copy.deepcopy(tree)
            for node in restored.iter('node'):node.attrib.pop('launch-prefix',None)
            assert ET.tostring(restored)==ET.tostring(ET.fromstring(original)),str(file)
            temp=file.with_name(file.name+'.round29_new');temp.write_bytes(ET.tostring(tree,encoding='utf-8'));oldsha=sha(file);os.replace(temp,file)
            changes.append(dict(file=str(file),old_sha256=oldsha,new_sha256=sha(file),change='launch-prefix only; XML parameters and node arguments unchanged',nodes=found))
    shell=runtime/'scripts/run_phase_c4_4_verified_regime_smoke.sh';text=shell.read_text();anchor='exec python -u src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py'
    assert text.count(anchor)==1
    prefix='/usr/bin/strace --seccomp-bpf -ff -yy -qq -ttt -s 4096 -e trace=%file,execve -o '+str(traces/'trace_vbc_deadline')+' -- '
    changed=text.replace(anchor,'exec '+prefix+anchor[len('exec '):]);temp=shell.with_name(shell.name+'.round29_new');temp.write_text(changed);temp.chmod(shell.stat().st_mode);oldsha=sha(shell);os.replace(temp,shell)
    changes.append(dict(file=str(shell),old_sha256=oldsha,new_sha256=sha(shell),change='File/exec-only launch prefix on VBC waypoint process; all arguments unchanged'))
    save(folder/'planner_only_trace_patch.json',dict(changes=changes,Gazebo_traced=False,supervisor_traced=False,whole_launcher_traced=False,syscalls='%file,execve',seccomp_bpf=True))
    return changes

def review(tag,armed=False):
    folder=OUT/'windows'/tag;rows=[];forbidden=[]
    for file in sorted((folder/'file_opens').glob('trace_*.*')):
        names=[]
        for line in file.read_text(errors='replace').splitlines():
            if not re.search(r'\b(?:open|openat|openat2|creat)\(',line):continue
            # Conservatively flag even failed attempts to access scene truth.
            for name in re.findall(r'"((?:\\.|[^"\\])*)"',line):
                names.append(name)
                if name.endswith(('.world','.sdf'))or Path(name).name in('scenes.json','generated_scene_binding.json','generated_physical_poses.json','final_manifest.json'):
                    forbidden.append(dict(trace=str(file),path=name,line=line))
        rows.append(dict(file=str(file),sha256=sha(file),queried_paths=sorted(set(names))))
    ready=(folder/('prearm_complete.json'if armed else'smoke_ready.json')).exists();ages=[json.loads(l)for f in folder.glob('freshness_checks_*.jsonl')for l in f.read_text().splitlines()]
    actors=json.loads((folder/'planner_trace_processes.json').read_text())['actors']
    required_native=any('local_sparse_scp_planner_node'in a['cmdline']for a in actors)
    required_waypoint=any('vbc_deadline_waypoint_online_node.py'in a['cmdline']for a in actors)
    passed=bool(rows)and required_native and required_waypoint and ready and bool(ages)and all(r['passed']for r in ages)and not forbidden
    result=dict(qualified=passed,tag=tag,planner_only_trace=True,whole_process_tracing=False,method='strace --seccomp-bpf -ff -e trace=%file,execve as planning-node launch-prefix only. Gazebo, safety supervisor and launcher remain untraced.',trace_files=rows,traced_actors=actors,mandatory_native_and_waypoint_traced=required_native and required_waypoint,forbidden=forbidden,readiness_passed=ready,actual_guard_checks=ages,scope='Unarmed low-overhead probe. This result permits the identical tracing method in R-GEN; it alone is not the armed-window NOLEAK proof.')
    if armed:
        result['scope']='Armed R-GEN complete planning-node file/exec traces from each planning process exec to shutdown; Gazebo and supervisors untraced.'
        result['qualified']=result['qualified']and json.loads((folder/'launch_classification.json').read_text())['arm_count']==1
        save(folder/'NOLEAK.json',result)
    else:
        save(folder/'low_overhead_probe.json',result);save(OUT/'NOLEAK/low_overhead_probe.json',result)
    return result

def probe():
    os.environ.update(CARE_ROUND25_COHORT='PROBE',CARE_FILE_OPEN_AUDIT='false')
    from register_windows import row_from
    row=row_from(dict(case='010',scene='baseline',repeat=1,group='nprobe',report_group='SMOKE',report_stack='F0L',rehearsal='NOLEAK-PROBE',deployment_smoke=True),0)
    immutable(OUT/'windows/preregistration_PROBE.json',dict(rows=[row],round=29,counted_start=False,purpose='Known original task010 unarmed planner-only tracing probe'))
    from harness import round25_windows as harness
    harness.register=lambda:[row]
    from run_round11_b import tag_for
    from readiness_pipe import install
    tag=tag_for(row,1);folder=OUT/'windows'/tag
    if(folder/'probe_started.json').exists():raise RuntimeError('No automatic repeated probe')
    install(folder);prepared=harness.prepare(0,1);patch_private(prepared)
    from disk_accounting import wait_ready,watch
    watch(tag,Path(prepared['folder']));d=wait_ready()
    if d['project_upper_bytes']+14e9>100e9:raise RuntimeError('14GB reserve unavailable')
    save(folder/'probe_started.json',dict(wall_ns=time.time_ns(),no_arm=True,counted_start=False))
    from host_control import allocation
    with allocation('Unarmed original010 planner-only low-overhead file/exec tracing probe'):
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('ladder29.py')),'--child',tag],start_new_session=True)
        seen={};deadline=time.monotonic()+650
        while p.poll()is None:
            for proc in Path('/proc').glob('[0-9]*'):
                try:
                    cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
                    if str(prepared['folder'])not in cmd:continue
                    status=dict(line.split(':',1)for line in(proc/'status').read_text().splitlines()if':'in line)
                    tracer=int(status['TracerPid'])
                    if tracer>0 and int(status['Tgid'])==int(proc.name):seen[proc.name]=dict(pid=int(proc.name),tracer_pid=tracer,cmdline=cmd,exe=str((proc/'exe').resolve()),wall_ns=time.time_ns())
                except(OSError,ValueError,KeyError):pass
            if time.monotonic()>deadline:raise RuntimeError('Probe launcher timeout; preserve owner process identity for cleanup')
            time.sleep(.5)
        save(folder/'planner_trace_processes.json',dict(actors=list(seen.values()),from_exec_by_private_launch_prefix=True))
    from launch_evidence import assess
    c=assess(tag,rehearsal=True);assert c['arm_count']==0 and c['tracker_original_outputs_total']==0
    subprocess.run([sys.executable,str(Path(__file__).with_name('review_prearm_stop.py')),tag],check=True)
    r=review(tag);print('LOW_OVERHEAD_PROBE',r['qualified'],'files',len(r['trace_files']),'forbidden',len(r['forbidden']),flush=True)
    return r
if __name__=='__main__':
    sys.path[:0]=[str(Path(__file__).parent/'harness'),str(WORKTREE/'experiments/viscdf_round22/harness')]
    probe()
