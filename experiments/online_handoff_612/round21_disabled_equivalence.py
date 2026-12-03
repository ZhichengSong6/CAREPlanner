"""Pair actual LV1 native decisions with all-input inactive-branch equivalence."""
import argparse,ast,difflib,subprocess,re,os
from pathlib import Path
from round21_protocol import stage,W
from run_round8_regression import load,save

def before(path):return subprocess.check_output(['git','show','e850a4e:'+path],cwd=W,text=True)
def strip_cpp(s):
 for include in ('#include <egocentric_arm_planner/numerical_box_recovery.hpp>\n','#include <care_confidence_map/anti_trap.hpp>\n'):s=s.replace(include,'')
 a=s.index('  const char* numerical_flag=');b=s.index('  KinematicBrakeBounds feasible_brake;',a);s=s[:a]+s[b:]
 s=s.replace(' && !(numerical_enabled && numerical_brake.valid)','')
 s=re.sub(r'      if\(numerical_enabled && numerical_brake.valid\)numerical_boxes_changed\+=includeNumericalBrake\(\n[^;]+;\n','',s)
 a=s.index('      // Probe/retry/ladder caps are proposal policy');b=s.index('      if (executable_velocity_knots.count(k))',a);s=s[:a]+s[b:]
 s=re.sub(r'        if\(numerical_enabled && numerical_brake.valid\)numerical_boxes_changed\+=includeNumericalBrake\(\n[^;]+;\n','',s)
 a=s.index('  if(numerical_enabled)ROS_INFO_STREAM');b=s.index('  // Certified-handoff boundary continuity.',a);s=s[:a]+s[b:]
 a=s.index('  if(care_confidence_map::antiTrapEnabled() && out.solved');b=s.index('  out.primitive_margin_recovery_points.erase',a);s=s[:a]+s[b:]
 return s

def stripped_python(text,kind):
 tree=ast.parse(text)
 class Strip(ast.NodeTransformer):
  def visit_FunctionDef(self,node):
   node=self.generic_visit(node)
   if kind=='rolling' and node.name=='_generate_active_set_waypoint':
    node.body=[s for s in node.body if not (isinstance(s,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='global_observer' for t in s.targets)) and not (isinstance(s,ast.If) and isinstance(s.test,ast.Compare) and isinstance(s.test.left,ast.Name) and s.test.left.id=='global_observer')]
   if kind=='online' and node.name=='_run_model_warmup':
    node.body=[s for s in node.body if not (isinstance(s,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='_global_observer' for t in s.targets)) and not (isinstance(s,ast.If) and 'CARE_GLOBAL_VIEW_SEARCH' in ast.dump(s.test))]
   if kind=='repair' and node.name=='proposal':
    node.body=[s for s in node.body if not (isinstance(s,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='global_observer' for t in s.targets)) and not (isinstance(s,ast.If) and isinstance(s.test,ast.Compare) and isinstance(s.test.left,ast.Name) and s.test.left.id=='global_observer')]
   return node
 return ast.dump(Strip().visit(tree),include_attributes=False)

def run(root):
 cases=[];path='src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp';old=before(path);new=strip_cpp((W/path).read_text());equal=[x.strip() for x in new.splitlines()]==[x.strip() for x in old.splitlines()]
 cases.append(dict(path=path,identical_inactive_source=equal,kind='Same source tokens and lines, ignoring indentation, after disabling diagnostic-only insertions; original numerical operations and safety rows identical for every input'))
 if not equal:save(stage(root)/'switch_replay/cpp_source_diff.json',list(difflib.unified_diff(old.splitlines(),new.splitlines()))[:200])
 for name,kind in [('vbc_deadline_waypoint_rolling_impl.py','rolling'),('vbc_deadline_waypoint_online_node.py','online'),('lv2_repair.py','repair')]:
  path='src/care_visibility_cdf/scripts/'+name;equal=stripped_python(before(path),kind)==stripped_python((W/path).read_text(),kind);cases.append(dict(path=path,identical_inactive_AST=equal))
 # Fixed-reference producer is absent in LV1 and exits before ROS initialization
 # when its parent switch is off. Retiming never modifies a signed trajectory.
 source=(W/'experiments/online_handoff_612/round20_fixed_reference.py').read_text();old_scope={'__name__':'round20_before'};new_scope={'__name__':'round21_after'};exec(compile(before('experiments/online_handoff_612/round20_fixed_reference.py'),'baseline','exec'),old_scope);exec(compile(source,'candidate','exec'),new_scope)
 previous=os.environ.get('CARE_FIXED_REFERENCE_REPLAY');os.environ['CARE_FIXED_REFERENCE_REPLAY']='false'
 try:cases.append(dict(path='round20_fixed_reference.main',same_disabled_decision=old_scope['main']()==new_scope['main']()==None))
 finally:
  if previous is None:os.environ.pop('CARE_FIXED_REFERENCE_REPLAY',None)
  else:os.environ['CARE_FIXED_REFERENCE_REPLAY']=previous
 native=load(stage(root)/'switch_replay/native_path_decisions.json');qp=load(stage(root)/'switch_replay/native_QP_decisions.json')
 passed=all(next(v for k,v in x.items() if k.startswith('identical_') or k=='same_disabled_decision') for x in cases) and native['identical']==native['native_path_decisions'] and qp['identical']==qp['decisions']
 result=dict(passed=passed,disabled_source_cases=cases,LV1_native_margin_decisions=dict(count=native['native_path_decisions'],identical=native['identical']),LV1_native_QP_decisions=dict(count=qp['decisions'],identical=qp['identical']),scope='Actual retained LV1 native decisions replayed individually; remaining disabled proposal/body-builder insertions reduce to identical baseline source/AST for all inputs. No claim of rerunning Gazebo or recovering missing unrecorded inputs.')
 save(stage(root)/'switch_replay/gate.json',result);print('Default-off decision and inactive-source gate',passed,cases,flush=True)
 if not passed:raise ValueError('Inactive decision equivalence not established')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
