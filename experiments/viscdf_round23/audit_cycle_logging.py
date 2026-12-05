"""Supplement only the new cycle records; do not rerun accepted DA/A1."""
import ast
import difflib
import subprocess
from round23_common import WORKTREE,OUT,sha,save

def run():
    cpp='src/egocentric_arm_planner/src/trajectory_execution_manager.cpp'
    py='src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py'
    before={r:subprocess.check_output(['git','show','4e0daf6:'+r],cwd=WORKTREE,text=True) for r in (cpp,py)}
    after={r:(WORKTREE/r).read_text() for r in (cpp,py)}
    block='''  struct CycleAudit {
    std::uint64_t began=care_velocity_controller::CommandAudit::begin();
    ~CycleAudit(){if(began)care_velocity_controller::CommandAudit::record(
        began,ros::Time::now().toNSec(),12,0,0,std::array<double,7>{});}
  } cycle_audit;
'''
    if after[cpp].count(block)!=1 or after[cpp].replace(block,'')!=before[cpp]:raise RuntimeError('Unrelated tracker modification')
    stripped=after[py].replace('        cycle_begin = command_audit.begin()\n','').replace('''        finally:
            if cycle_begin:
                command_audit.record(cycle_begin, rospy.Time.now().to_nsec(), 13, 0, 0, [0.] * 7)
''','')
    if stripped!=before[py]:raise RuntimeError('Unrelated limiter modification')
    rows=[]
    for rel in (cpp,py):
        a,b=before[rel].splitlines(),after[rel].splitlines()
        hunks=[dict(before=[i+1,z],after=[j+1,k]) for op,i,z,j,k in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal']
        rows.append(dict(file=rel,sha256=sha(WORKTREE/rel),hunks=hunks,control='CARE_COMMAND_AUDIT_LOG',
            role='Only full callback timing records: tracker stage12, limiter stage13. OFF no clock/file; original callback control and numeric bodies byte-identical after removing explicit recording blocks.'))
    result=dict(passed=True,base_commit='4e0daf6',new_production_files=rows,accepted_DA_rerun=False,accepted_A1_rerun=False,
        numerical_logic_changed=False,existing_limiter_62149_boundary_evidence='Still applies to unchanged _timer_tick; new wrapper only records its full callback duration')
    save(OUT/'DA/cycle_logging_supplement.json',result);print(result)

if __name__=='__main__':run()
