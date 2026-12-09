"""Append actual planning-only open dependencies; never overwrite the Round28 list."""
import shutil,zipfile
from round26_common import *

def run():
    tag='c639rg019e1';folder=OUT/'windows'/tag;stage=OUT/'DEPS/R_GEN_planning_trace_review';stage.mkdir(parents=True,exist_ok=True)
    shutil.copy2(folder/'prepared.json',stage/'prepared.json');traces=stage/'file_opens';traces.mkdir(exist_ok=True)
    archive=OUT/'decision_audit'/tag/'planning_file_traces.zip'
    with zipfile.ZipFile(archive)as z:
        for i,n in enumerate(sorted(z.namelist())):(traces/('trace.%d'%i)).write_bytes(z.read(n))
    from open_dependencies import collect
    result=collect(stage);detail=json.loads(Path(result['opened_files']).read_text());detail['scope']='Only the actually traced F0L planning nodes during armed R-GEN. Not whole-launch coverage; Gazebo, supervisor and launcher were not traced. No DEPS launch gate.';save(result['opened_files'],detail);result['opened_files_sha256']=sha(result['opened_files'])
    value=dict(round=29,append_only=True,parent_list=str(R28/'DEPS'),source_trace_zip=str(archive),source_trace_sha256=sha(archive),covered_configurations=['F0L / GEN04 / task019 / armed R-GEN'],other_configurations='Not traced in this round; deployment smoke qualification is separate and not claimed as file-open coverage.',result=result,static_files=len(result['static_inputs']),static_bytes=sum(r['bytes']for r in result['static_inputs']),missing_static_inputs_explicit=True,not_a_launch_gate=True)
    save(OUT/'DEPS/actual_additions29.json',value)
    save(OUT/'DEPS/whitelist_append29.json',dict(source_sha256=sha(OUT/'DEPS/actual_additions29.json'),files=result['static_inputs'],future_cleanup_must_protect=True,historical_whitelist_unchanged=True))
    print('DEPS_APPEND',value['static_files'],value['static_bytes'],'missing',len(result['missing_static_inputs']),'unresolved',len(result['unresolved_successes']),flush=True)
if __name__=='__main__':run()
