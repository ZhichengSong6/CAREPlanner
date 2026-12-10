"""Meaningful regression checks for the actual P0 failure and cube encoding."""
import ast,subprocess,sys
import numpy as np
from common30 import *
def run():
    auditor=Path(__file__).with_name('audit30.py').resolve();runs=[]
    for cwd in(WORKTREE,ROOT):
        p=subprocess.run([sys.executable,str(auditor)],cwd=cwd,capture_output=True,text=True)
        if p.returncode:raise RuntimeError(p.stdout+p.stderr)
        runs.append(dict(cwd=str(cwd),absolute_entrypoint_passed=True))
    from diagnostic_geometry30 import merged_cubes
    # Exact volume and membership, including a deliberately missing mask cell.
    indices=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,1]],int)
    boxes=merged_cubes(indices)
    assert abs(np.prod(boxes[:,3:],axis=1).sum()-len(indices)*.05**3)<1e-12
    grid=np.indices((3,3,3)).reshape(3,-1).T;xyz=np.array([-.95,-.95,0.])+.05*grid
    inside=np.any(np.all(abs(xyz[:,None]-boxes[None,:,:3])<=boxes[None,:,3:]/2+1e-12,axis=2),axis=1)
    assert {tuple(v)for v in grid[inside]}=={tuple(v)for v in indices}
    # Actual retained terminal print, including a missing optional key.
    native=ROOT/'.runtime_tmp/c639g04019e1/baseline/run_full48.py'
    if not native.exists():
        native=next((ROOT/'.runtime_tmp').glob('c639*/baseline/run_full48.py'))
    text=native.read_text();old="strict=record['result']['strict_success']";new="strict=record['result'].get('strict_success')"
    assert text.count(old)==1
    def stripped(text):
        tree=ast.parse(text)
        for node in ast.walk(tree):
            for field,value in ast.iter_fields(node):
                if isinstance(value,list):setattr(node,field,[x for x in value if not(isinstance(x,ast.Expr)and isinstance(x.value,ast.Call)and isinstance(x.value.func,ast.Name)and x.value.func.id=='print')])
        return ast.dump(tree,include_attributes=False)
    assert stripped(text)==stripped(text.replace(old,new))
    record={'result':{}};assert record['result'].get('strict_success')is None
    save(OUT/'checks/offline_regressions.json',dict(qualified=True,wall_ns=time.time_ns(),path_regression=runs,exact_cube_union_membership=True,missing_mount_cell_not_filled=True,strict_success_AST_only_print=True,strict_success_live_validation=False,P0_stop_not_cleared=True,no_simulation_started=True));print('OFFLINE_REGRESSIONS_PASS',flush=True)
if __name__=='__main__':run()
