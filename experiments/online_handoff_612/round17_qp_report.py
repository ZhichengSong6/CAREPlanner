"""Exact retained hard-QP feasibility/IIS; row-family layout from native capture."""
import argparse
from pathlib import Path
from collections import Counter,defaultdict
from round13_qp_conflicts import conflicts
from round17_protocol import stage,sha
from run_round8_regression import load,save


def family(row,p):
    if row.get('cdf') is not None:return 'occupied_cdf' if row['cdf']['source']==1 else 'unknown_cdf'
    if row['kind']=='box':
        nq=p['A']['shape'][0];nu=nq  # Native n_q=n_u=n_eq=K*dof; acceleration rows include K+1.
        return 'joint_position_box' if row['index']<nq else 'joint_velocity_box' if row['index']<nq+nu else 'material_speed_auxiliary_box'
    if row['kind']=='equality':return 'initial_state_or_position_integration'
    i=row['index'];last=0
    for end,name in [('acceleration_end','joint_acceleration'),('cdf_end','cdf'),('primitive_end','primitive_observation'),('shell_end','shell'),('joint_limit_end','joint_executable_limit'),('material_speed_end','unified_material_speed')]:
        if last<=i<p['row_layout'][end]:return name
        last=p['row_layout'][end]
    return 'unrecorded'


def run(root,tag):
    folder=stage(root)/'ta_qp'/tag;folder.mkdir(parents=True,exist_ok=True);rows=[]
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime'
    for p in sorted(rt.glob('*/qp_conflict_*.json')):
        dest=folder/(p.stem+'.json');original=load(p);stamp=original['query_stamp_ns']
        if dest.exists() and 'error' not in load(dest):r=load(dest)
        else:
            try:
                r=conflicts(original)
                for x in r['conflicts']:x['family']=family(x,original)
                r.update(source=str(p),source_sha256=sha(p),query_stamp_ns=stamp,native_status=original['status'],
                    row_layout=original['row_layout'],initial_q=original['initial_q'],initial_command_velocity=original['initial_velocity'])
            except Exception as e:r=dict(source=str(p),source_sha256=sha(p),query_stamp_ns=stamp,error=repr(e))
            save(dest,r)
        rows.append(r);print(tag,p.name,'feasible',r.get('feasible'),'families',sorted({x['family'] for x in r.get('conflicts',[])}),flush=True)
    queries=defaultdict(list)
    for r in rows:queries[r['query_stamp_ns']].append(r)
    summary=dict(tag=tag,retained_failure_matrices=len(rows),feasible=sum(r.get('feasible') is True for r in rows),
        infeasible=sum(r.get('feasible') is False for r in rows),errors=sum('error' in r for r in rows),
        unique_queries=len(queries),families=dict(Counter(f for r in rows for f in {x['family'] for x in r.get('conflicts',[])})),
        per_query={str(k):dict(matrix_count=len(v),infeasible=sum(r.get('feasible') is False for r in v),
            families=sorted({x['family'] for r in v for x in r.get('conflicts',[])})) for k,v in queries.items()},
        note='Hard-QP scalar deletion-minimal infeasible subsets; not unique IIS. Native captured layout determines families. Successful QPs need no failure certificate.')
    save(folder/'summary.json',summary)
    return summary

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
