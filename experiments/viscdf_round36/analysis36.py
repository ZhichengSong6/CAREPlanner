"""Preregistered paired analysis of the completed synchronous rounds."""
import collections
import math

import numpy as np

from common36 import ARMS, OUT, R34, SEED, freeze, order, read, save, sha

REPLICATES=10_000


def register():
    freeze(OUT/'DR/analysis.json',dict(preregistered=True,seed=SEED,replicates=REPLICATES,
        primary='Exact two-sided sign test of per-layout arrival counts, zero differences discarded.',
        multiplicity='Three AV vs F0L primary p values adjusted together with Holm stepdown.',
        discontinuation='Only registers complete layout×repeat blocks and reports all omitted blocks.',
        seeing='Pooling uncensored target outcomes, paired whole-layout resampling, comparison AV minus F0L.',
        time='Geometric mean of AV/F0L simulation duration for joint arrivals, paired whole-layout bootstrap.',
        drift='Report Round36 versus Round34 F0L per-layout counts, flag absolute total difference at least six with full repetitions.',
        source_sha256=sha(__file__)))


def sign_test(positive, negative):
    n=positive+negative
    if not n:
        return 1.
    return min(1.,2*sum(math.comb(n,i) for i in range(min(positive,negative)+1))/2**n)


def holm(pvalues):
    ordered=sorted(pvalues,key=pvalues.get)
    largest=0.
    adjusted={}
    for offset,name in enumerate(ordered):
        largest=max(largest,min(1.,(len(ordered)-offset)*pvalues[name]))
        adjusted[name]=largest
    return adjusted


def stats(arm, groups):
    layout_count=len(groups)
    outcomes=[records for blocks in groups for records in blocks]
    paired=[(b['F0L'],b[arm]) for b in outcomes]
    differences=[sum(b['F0L']['reached']-b[arm]['reached'] for b in group) for group in groups]
    direct=sum(x>0 for x in differences),sum(x<0 for x in differences)
    bootstrap_rows=[]
    for group in groups:
        measures=np.zeros(6)
        for b in group:
            base,value=b['F0L'],b[arm]
            for i, outlet in enumerate((base,value)):
                measures[2*i]+=outlet['selected_sensor_3s']['seen']
                measures[2*i+1]+=outlet['selected_sensor_3s']['observed']
            if base['reached'] and value['reached']:
                measures[4]+=math.log(value['arrival_sim_s']/base['arrival_sim_s'])
                measures[5]+=1
        bootstrap_rows.append(measures)
    v=np.asarray(bootstrap_rows)
    boot=v[np.random.default_rng(SEED).integers(0,layout_count,size=(REPLICATES,layout_count))].sum(axis=1)
    valid=(boot[:,1]>0)&(boot[:,3]>0)
    seen_delta=boot[valid,2]/boot[valid,3]-boot[valid,0]/boot[valid,1]
    valid=boot[:,5]>0
    duration=np.exp(boot[valid,4]/boot[valid,5])
    totals=v.sum(axis=0)
    bounds=lambda a:np.percentile(a,[2.5,97.5]).tolist() if len(a) else None
    return dict(arm=arm,sign_positive_F0L=direct[0],sign_positive_AV=direct[1],
                sign_ties=layout_count-sum(direct),p=sign_test(*direct),
                F0L_only=sum(a['reached'] and not b['reached'] for a,b in paired),
                AV_only=sum(b['reached'] and not a['reached'] for a,b in paired),
                seen_F0L=totals[0:2].astype(int).tolist(),seen_AV=totals[2:4].astype(int).tolist(),
                seen_delta_ci=bounds(seen_delta),n_joint_arrivals=int(totals[5]),
                time_ratio_gm=float(np.exp(totals[4]/totals[5])) if totals[5] else None,
                time_ratio_ci=bounds(duration),
                cumulative_waiting_s={key:float(np.median([b[key]['cumulative_waiting_s'] for b in outcomes]))
                                      for key in ('F0L',arm)},
                named_holds={key:dict(collections.Counter(kind for b in outcomes for kind in b[key]['named_hold_types']))
                             for key in ('F0L',arm)})


def analyze(path):
    """Input contains one independently qualified result per launched ablation slot."""
    register()
    accepted={}
    for record in read(path)['rows']:
        key=(record['layout'],record['repeat'],record['arm'])
        if key in accepted:
            raise RuntimeError('Duplicate synchronous slot in scored results')
        accepted[key]=record
    planned={(r['layout'],r['repeat'],r['arm']) for r in order()}
    if not accepted.keys()<=planned:
        raise RuntimeError('Unexpected result outside preregistered development slots')
    complete=[]
    paired=collections.defaultdict(list)
    for index,repeat in sorted({(i,r) for i,r,_ in planned}):
        keys=[(index,repeat,arm) for arm in ARMS]
        if all(key in accepted for key in keys):
            block={key[2]:accepted[key] for key in keys}
            complete.append(block)
            paired[index].append(block)
    results=[stats(arm,list(paired.values())) for arm in ARMS[1:]] if complete else []
    adjusted=holm({r['arm']:r['p'] for r in results})
    for r in results:
        r['p_holm']=adjusted[r['arm']]
    historical=collections.Counter(r['scene_idx'] for r in read(R34/'PKG/v7/corridor_results.json') if r['reached'])
    drift=[dict(layout=idx, historical=historical[idx],
                current=sum(accepted[(idx,r,'F0L')]['reached'] for r in (1,2) if (idx,r,'F0L') in accepted))
           for idx in paired]
    delta=sum(r['current']-r['historical'] for r in drift) if len(complete)==32 else None
    save(OUT/'ABL/pairs.json',dict(blocks=complete, comparisons=results, drift=drift,drift_delta=delta,
          drift_flag=abs(delta)>=6 if delta is not None else None, scored=len(accepted),scheduled=len(planned),
          partial_repeat_design=len(complete)!=32))


if __name__=='__main__':
    import sys
    analyze(sys.argv[1]) if len(sys.argv)>1 else register()
