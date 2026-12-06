"""Isolated diagnostic adapter; never modifies a production source/header."""
import shlex,subprocess
from round25_common import *

def run(source=None,build_root=None,output_root=None):
    source=Path(source) if source else WORKTREE/'experiments/viscdf_round25/tb3_cf_api.cpp'
    build_root=Path(build_root) if build_root else TMP/'native_cf'
    output_root=Path(output_root) if output_root else OUT/'TB3/CF'
    header=WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_parameters.hpp';text=header.read_text()
    marker='  double error(const std::string& name,double speed)const{'
    replacement=marker+'''
    if(role_=="M"){
      if(!diagnostic_ready_)throw std::runtime_error("Offline TB3 error bounds not installed");
      const auto& names=movingLinks();auto it=std::find(names.begin(),names.end(),name);
      if(it==names.end())throw std::runtime_error("Offline TB3 unknown link");return diagnostic_error_[it-names.begin()];
    }
'''
    if text.count(marker)!=1:raise RuntimeError('Original error reader signature changed')
    text=text.replace(marker,replacement)
    marker='  double materialPad('
    methods='''  void setDiagnosticErrors(const Joint& values){
    if(role_!="M")throw std::runtime_error("Offline TB3 requires M role");
    for(double value:values)if(!std::isfinite(value)||value<0.)throw std::runtime_error("Invalid offline TB3 error bound");
    diagnostic_error_=values;diagnostic_ready_=true;
  }
  void clearDiagnosticErrors(){diagnostic_ready_=false;}
'''
    if text.count(marker)!=1:raise RuntimeError('Material-pad reader signature changed')
    text=text.replace(marker,methods+marker).replace(' private:\n',' private:\n  Joint diagnostic_error_{};bool diagnostic_ready_=false;\n')
    local=build_root/'include/care_confidence_map/tb1_parameters.hpp';local.parent.mkdir(parents=True,exist_ok=True);local.write_text(text)
    runtime=ROOT/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime';base=runtime/'build/care_confidence_map';name='trajectory_vbc_selector_temporal_cluster_node';recipe=base/'CMakeFiles'/(name+'.dir')
    def norm(s):return s.replace(str(runtime).replace('r1_unknown_task_lookahead_','r1_unknown_task_continuation_'),str(runtime))
    settings=dict(line.split(' = ',1)for line in norm((recipe/'flags.make').read_text()).splitlines()if' = 'in line)
    flags=[word for key in('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')for word in shlex.split(settings[key])]
    includes=['-I'+str(local.parents[1])]+['-I'+str(WORKTREE/'src'/p/'include')for p in('egocentric_arm_planner','care_confidence_map','care_collision_cdf','care_velocity_controller','arm_model','arm_trajectory')]
    includes.append('-I'+str(ROOT/'.runtime_tmp/c629_build/LV2/tree/src/care_confidence_map/include'))
    obj=build_root/'tb3_cf.o';deps=obj.with_suffix('.d');binary=build_root/'tb3_cf.so'
    command=['/usr/bin/c++',*includes,*flags,'-fPIC','-fvisibility=hidden','-MMD','-MF',str(deps),'-c',str(source),'-o',str(obj)]
    subprocess.run(command,cwd=base,check=True)
    link=shlex.split(norm((recipe/'link.txt').read_text()));objects=[p for p in link if p.startswith('CMakeFiles/'+name+'.dir/src/')and p.endswith('.cpp.o')];at=link.index(objects[0]);link=[p for p in link if p not in objects];link.insert(at,str(obj));link.insert(1,'-shared');link[link.index('-o')+1]=str(binary)
    baseline=json.loads((WORKTREE/'experiments/viscdf_round22/baseline.json').read_text());libs={Path(v['file']).name:v['file']for v in baseline['F0_binaries'].values()if v['file'].endswith('.so')};link=[libs.get(Path(w).name,w)if w.endswith('.so')else w for w in link]
    subprocess.run([*link,'-lcrypto','-pthread'],cwd=base,check=True)
    dep=deps.read_text()
    if str(local)not in dep or any(s in dep for s in('brake_bound_b3','brake_table_b3','brake_safety_b3')):raise RuntimeError('Diagnostic include isolation failed')
    initial=json.loads((R24/'TB2/e_M.json').read_text());initial['e_m']={k:[0.]*len(initial['speed_upper_mps'])for k in LINKS};initial.update(qualified=False,diagnostic_initialization_only=True,tracking_errors='M error access throws unless the current call installed registered external bounds; zeros are never a fallback.')
    save(output_root/'geometry_initialization.json',initial)
    save(output_root/'build.json',dict(file=str(binary),sha256=sha(binary),source_sha256=sha(source),original_header_sha256=sha(header),isolated_header=str(local),isolated_header_sha256=sha(local),
         canonical_motion_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),compile_command=command,link_command=link,
         diagnostic_only=True,no_task_or_controller_entry=True,production_headers_modified=False,model_qualified=False))
    print('TB3 diagnostic CF adapter built',sha(binary),flush=True)

if __name__=='__main__':
    with allocation('Round25 isolated diagnostic CF compilation'):run()
