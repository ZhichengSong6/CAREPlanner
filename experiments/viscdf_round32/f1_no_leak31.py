"""F1 extends the qualified planner-only trace check to diagnostic witnesses."""
import re
from common31 import *
SENSITIVE=('/P1/search/','/P1/D1/','/GEN_versions/','/DEVB/','/sealed_test/','/sealed_actual_guard/')
def forbidden(path):
    value=str(path)
    return (any(piece in value for piece in SENSITIVE)or value.endswith(('.world','.sdf'))or
        Path(value).name in('generated_scene_binding.json','generated_physical_poses.json','final_manifest.json','physical_scene.json','actual_guard_manifest.json','full_guard_path.npz','feasible_path.npz'))
def review(tag):
    from file_probe29 import review as original
    prior=original(tag,armed=True);folder=OUT/'windows'/tag;violations=[];files=[];opened=set()
    for p in sorted((folder/'file_opens').glob('trace_*.*')):
        files.append(dict(file=str(p),sha256=sha(p)))
        for line in p.read_text(errors='replace').splitlines():
            if not re.search(r'\b(?:open|openat|openat2|creat)\(',line):continue
            paths=re.findall(r'"((?:\\.|[^"\\])*)"',line)
            # -yy annotates actual returned file descriptors with resolved paths.
            match=re.search(r'=\s*[0-9]+<([^>]+)>',line)
            if match:paths.append(match[1]);opened.add(match[1])
            for path in paths:
                if forbidden(path):violations.append(dict(trace=str(p),path=path,line=line))
    value=dict(qualified=prior['qualified']and not violations,tag=tag,original_planner_only_proof_sha256=sha(folder/'NOLEAK.json'),trace_files=files,successful_open_paths=len(opened),violations=violations,
        forbidden_scope='P1 diagnostic/search witnesses; GEN true scene files; test geometry and witnesses; dev-B proofs. Robot URDFs and sensor model geometry remain required deployment dependencies.',original_low_overhead_method_unchanged=True)
    save(folder/'F1_NOLEAK.json',value);assert value['qualified'],'F1 diagnostic/scene truth access detected';print('F1_NOLEAK_PASS',tag,flush=True);return value

def fixture():
    for p in('/project/P1/search/development/19_rrt.npz','/project/GEN_versions/v1/scene.json','/project/sealed_test/19.json','scene.world','physical_scene.json'):assert forbidden(p)
    for p in('/project/src/arm_description/urdf/Arm.urdf','/project/model.pt','/project/windows/tag/viscdf_audit/f1_decisions.jsonl'):assert not forbidden(p)
    save(OUT/'F1/checks'/('NOLEAK_fixture_'+str(time.time_ns())+'.json'),dict(qualified=True,cwd=os.getcwd(),source_sha256=sha(__file__),no_process_or_file_access_tracing_started=True))
if __name__=='__main__':
    import sys
    fixture()if len(sys.argv)==1 else review(sys.argv[1])
