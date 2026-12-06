"""Fixed metric summaries and paired window-cluster bootstrap for VQ."""
from collections import Counter
import numpy as np
from round25_common import *

METRICS=['target_any_fraction','target_selected_fraction','unknown_visible','joint_distance_rad','early_half_target_any_fraction','wall_s','failure']

def entry(file):
    row=json.loads(file.read_text());p=row['proposal'];values=dict(row['metrics'])
    # No returned sensor is a failed selection, not a successful trial removed
    # from the denominator. Preserve raw null identity while scoring its hit0.
    if not p['found']and values['target_selected_fraction']is None:values['target_selected_fraction']=0.
    return dict(values,wall_s=p['wall_s'],failure=float(not p['found']))

def run():
    data=json.loads((OUT/'VQ/states.json').read_text());rows=[]
    for state in data['rows']:
        r=dict(state_id=state['id'],tag=state['tag'],stack=state['stack'],restorable=state['restorable'])
        if not state['restorable']:r['reason']=state['reason'];rows.append(r);continue
        folder=OUT/'VQ/proposals'/state['id'];v=entry(folder/'V.json');a=entry(folder/'A.json');random=[entry(folder/('R_%d.json'%seed))for seed in range(2026120648,2026120653)]
        average={};ranges={};supported={}
        for metric in METRICS:
            xs=[x[metric]for x in random if x[metric]is not None];average[metric]=None if not xs else float(np.mean(xs));ranges[metric]=None if not xs else[float(min(xs)),float(max(xs))];supported[metric]=len(xs)
        r.update(V=v,A=a,R_mean=average,R_range=ranges,R_defined_seeds=supported,emitted_after_task_success=state['emitted_after_task_success']);rows.append(r)
    primary=[r for r in rows if r['stack']=='F0L'and r['restorable']];groups=sorted(set(r['tag']for r in primary));rng=np.random.RandomState(2026120653)
    indices=[np.flatnonzero([r['tag']==g for r in primary])for g in groups];draws=rng.randint(0,len(groups),size=(10000,len(groups)))
    comparisons=[]
    for alternative in('A','R_mean'):
        for metric in METRICS:
            difference=np.asarray([np.nan if r['V'][metric]is None or r[alternative][metric]is None else r['V'][metric]-r[alternative][metric]for r in primary])
            finite=np.isfinite(difference);samples=[]
            for draw in draws:
                values=difference[np.concatenate([indices[i]for i in draw])];values=values[np.isfinite(values)]
                if len(values):samples.append(float(np.median(values)))
            comparisons.append(dict(comparison='V-'+alternative,metric=metric,paired_states=int(finite.sum()),
                 median_paired_difference=None if not finite.any()else float(np.median(difference[finite])),
                 cluster_bootstrap_95CI=None if not samples else np.percentile(samples,[2.5,97.5]).tolist(),bootstrap_draws=len(samples),windows=len(groups)))
    aggregate=[]
    for stack in('F0L','AV-A'):
        subset=[r for r in rows if r['stack']==stack and r['restorable']]
        for method in('V','A','R_mean'):
            summary={}
            for metric in METRICS:
                xs=[r[method][metric]for r in subset if r[method][metric]is not None]
                summary[metric]=dict(defined_states=len(xs),mean=None if not xs else float(np.mean(xs)),median=None if not xs else float(np.median(xs)))
            aggregate.append(dict(source_stack=stack,method=method,states=len(subset),metrics=summary))
    cap=[]
    for state in data['rows']:
        if not state['restorable']:continue
        for seed in range(2026120648,2026120653):
            r=json.loads((OUT/'VQ/proposals'/state['id']/('R_%d.json'%seed)).read_text());p=r['proposal']
            cap.append(p['candidate_poses']<=4 and p['filter_calls']<=4 and r['VisCDF_queries']==0)
    if not all(cap):raise RuntimeError('Random policy budget/neural trap failed')
    save(OUT/'VQ/summary.json',dict(rows=rows,aggregate=aggregate,paired_comparisons=comparisons,
         missing_primary_states=[r['state_id']for r in rows if r['stack']=='F0L'and not r['restorable']],
         bootstrap=dict(seed=2026120653,replicates=10000,unit='window',statistic='Median of statewise paired differences; retain every state in each sampled window',observed_windows=groups),
         random_budget_checks=dict(passed=all(cap),proposals=len(cap),candidate_cap=4,full_native_filter_call_cap=4,VisCDF_queries=0),
         scope='F0L45/50 uniquely restorable states from8 windows; entire015D window unavailable. All6 AV-A states separate. R is a mean over five fixed seeds; per-state ranges are reported. Failure counts contribute0 to visibility/UNKNOWN count; joint distance is conditional on a returned pose. A scalar fallback is a returned F0 proposal, disclosed separately in raw proposals.',
         geometry_scope='Exact O3 at the returned pose.20-point straight interpolation early-half visibility is a sampled approximation, not an executed path or reachability proof.',
         limitation='The missing015D window limits generalization. These frozen-state scores cannot replace online arrival/safety results.'))
    print('VQ summaries',len(primary),'states',len(groups),'windows',len(cap),'random proposals',flush=True)
    for r in comparisons:print(r['comparison'],r['metric'],r['median_paired_difference'],r['cluster_bootstrap_95CI'],flush=True)

if __name__=='__main__':run()
