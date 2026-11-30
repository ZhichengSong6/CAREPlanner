"""Identify a deletion-minimal conflicting row set in each retained hard QP."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, eye, vstack


def matrix(record):
    a = np.asarray(record['coo']).reshape(-1, 3)
    return coo_matrix((a[:, 2], (a[:, 0].astype(int), a[:, 1].astype(int))),
                      shape=record['shape']).tocsr()


def conflicts(problem):
    g, a = matrix(problem['G']), matrix(problem['A'])
    n = g.shape[1]
    cdf = {r['matrix_row']: r for r in problem['cdf_rows']}
    blocks, limits, identities = [], [], []
    for name, rows, lower, upper in (
            ('row', g, problem['h_l'], problem['h_u']),
            ('equality', a, problem['b'], problem['b']),
            ('box', eye(n, format='csr'), problem['x_l'], problem['x_u'])):
        for side, values, sign in (('lower', lower, -1), ('upper', upper, 1)):
            values = np.asarray(values, float)
            valid = np.isfinite(values) & (np.abs(values) < 1e20)
            blocks.append(sign * rows[valid])
            limits.extend(sign * values[valid])
            identities.extend(dict(kind=name, index=int(i), side=side,
                                   cdf=cdf.get(int(i)) if name == 'row' else None)
                              for i in np.flatnonzero(valid))
    constraints, limits = vstack(blocks).tocsr(), np.asarray(limits)
    def solve(indices):
        return linprog(np.zeros(n), A_ub=constraints[indices], b_ub=limits[indices],
                       bounds=[(None,None)]*n, method='highs')
    indices = np.arange(len(limits))
    original = solve(indices)
    if original.success:
        return dict(feasible=True, conflicts=[])
    if original.status != 2:
        raise RuntimeError(original.message)
    # Remove blocks, then individual rows. Infeasibility is retained after
    # every removal, so the final certificate is independently replayable.
    chunk = max(1, len(indices)//2)
    while chunk:
        start = 0
        while start < len(indices):
            trial = np.r_[indices[:start], indices[start+chunk:]]
            result = solve(trial)
            if result.status == 2:
                indices = trial
            elif result.success:
                start += chunk
            else:
                raise RuntimeError(result.message)
        chunk //= 2
    rows=[]
    for i in indices:
        row=constraints.getrow(i)
        identity=identities[i]
        family='unrecorded_row_family'
        bound_source='not_recorded'
        if identity['cdf'] is not None:
            family=('occupied_cdf' if identity['cdf']['source']==1 else 'unknown_cdf')
            bound_source='cdf_row_margin'
        elif identity['kind']=='box':
            family='variable_bound'
            bound_source='original_variable_box'
        elif identity['kind']=='row' and row.nnz and (row.indices>=n-a.shape[0]).all() and (row.data>0).all():
            family='unified_material_speed'
            bound_source='solverMarginBounds lever-weighted magnitude cap'
        elif identity['kind']=='row' and identity['index']<147:
            family='joint_acceleration'
            bound_source='command boundary or consecutive-knot acceleration bound'
        rows.append(dict(identity,family=family,bound_source=bound_source,
                         coefficients=list(zip(row.indices.tolist(),row.data.tolist())),
                         upper_bound=float(limits[i])))
    variable_floors={r['index']:-r['upper_bound'] for r in rows
                     if r['kind']=='box' and r['side']=='lower'}
    for row in rows:
        if row['family']=='unified_material_speed':
            required=sum(coefficient*variable_floors.get(index,0.)
                         for index,coefficient in row['coefficients'])
            row['minimum_from_conflicting_bounds']=required
            row['excess_over_speed_cap_mps']=required-row['upper_bound']
    previous=initial_q=None
    if a.shape[0]>=7 and a.shape[1]>=a.shape[0]+7:
        previous=.5*(np.asarray(problem['h_l'][:7])+np.asarray(problem['h_u'][:7]))
        velocity_first=a.shape[0]
        initial_q=np.asarray(problem['b'][:7])+np.array([a[j,velocity_first+j] for j in range(7)])*previous
    return dict(feasible=False, conflicts=rows,
                planning_start_q_reconstructed=initial_q.tolist() if initial_q is not None else None,
                query_stamp_ns=problem['query_stamp_ns'],
                previous_command_from_acceleration_rows=previous.tolist() if previous is not None else None,
                additional_unknown_margin_hypothesis_supported=False,
                minimality='Removing any one listed scalar inequality makes this subsystem feasible.',
                missing_metadata=['measured velocity','non-CDF row family','exact per-row margin provenance',
                                  'k=0 nonlinear distance for constraints without geometry'])


def main(workspace, output):
    previous=workspace/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round12/e/archived_qp_budgets.json'
    rows=[]
    for record in json.loads(previous.read_text())['reports']:
        runtime=workspace/'.runtime_tmp'/record['tag']/'baseline/fixed/runtime'
        source=next(runtime.glob('outputs/c5_5_vbc_gcdf_regime/*/'+record['name']))
        result=conflicts(json.loads(source.read_text()))
        rows.append(dict(tag=record['tag'],source=str(source),**result))
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(rows,indent=2)+'\n')
        print(record['tag'],len(result['conflicts']),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('workspace',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    main(args.workspace,args.output)
