"""Registered paper comparisons; no comparative output before all108 inputs."""
import itertools,math
from decimal import Decimal
import numpy as np
from round26_common import *
from initialize import TASKS,MODES

def wilson(k,n):
    z=1.959963984540054;p=k/n;scale=1+z*z/n
    center=(p+z*z/(2*n))/scale
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/scale
    return [max(0.,center-half),min(1.,center+half)]

def signed_rank(a,b):
    # Native reported decimal seconds determine ties; binary subtraction must
    # not turn two equal decimal absolute differences into unequal ranks.
    d=[Decimal(str(y))-Decimal(str(x))for x,y in zip(a,b)]
    nonzero=[v for v in d if v];absolute=sorted(abs(v)for v in nonzero);ranks=[]
    for v in nonzero:
        positions=[i+1 for i,t in enumerate(absolute)if t==abs(v)]
        ranks.append(sum(positions)/len(positions))
    positive=sum(r for r,v in zip(ranks,nonzero)if v>0);total=sum(ranks)
    sums=[sum(r for r,s in zip(ranks,signs)if s)for signs in itertools.product((0,1),repeat=len(ranks))]
    left=sum(v<=positive for v in sums)/len(sums);right=sum(v>=positive for v in sums)/len(sums)
    return dict(p_two_sided=min(1.,2*min(left,right)),W_plus=positive,W_min=min(positive,total-positive),
        task_pairs=len(d),effective_n=len(nonzero),zeros=len(d)-len(nonzero),exact_sign_enumeration=len(sums))

def collect():
    rows={};sources=[]
    for root in(R25,OUT):
        ledger=root/'windows/starts.jsonl'
        if not ledger.exists():continue
        for line in ledger.open():
            tag=json.loads(line)['tag'];folder=root/'windows'/tag;cls=folder/'launch_classification.json'
            if not cls.exists()or json.loads(cls.read_text())['category']!='formal':continue
            if root==OUT:
                from facility_exclusion import excluded
                if excluded(folder):continue
            p=folder/'prepared.json';prepared=json.loads(p.read_text())
            plan=json.loads(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text())['rows'][prepared['index']]
            mode=plan['report_stack']
            if root==R25 and mode not in('AV-R','AV-G','AV-RG'):continue
            if root==OUT and plan.get('report_group')!='REPEAT':continue
            result_path=folder/'result.json';qualification=folder/'record_qualification.json'
            if not result_path.exists()or not qualification.exists():continue
            result=json.loads(result_path.read_text())
            if not json.loads(qualification.read_text())['qualified']or not result['safety_pass']:
                raise RuntimeError('Qualified safe result required; do not drop a failed formal window')
            task=(plan['case'],plan['scene']);repeat=plan['repeat'];key=(mode,task,repeat)
            if key in rows:raise RuntimeError('Duplicate repeated-task identity')
            d4_path=root/'VisCDF_online'/tag/'D4.json';d4=json.loads(d4_path.read_text())
            visible=[r['selected_then_seen_3s']for r in d4['rows']]
            counts={}
            for kind in('selected_sensor','any_sensor'):
                values=[v for r in visible for v in(r[kind]or[])]
                counts[kind]=dict(hits=sum(v is True for v in values),observable=sum(v is not None for v in values),censored=sum(v is None for v in values))
            if counts['selected_sensor']['hits']!=result['selected_then_seen_sensor']or counts['any_sensor']['hits']!=result['selected_then_seen_any']:
                raise RuntimeError('D4 target counts differ from original result')
            rows[key]=dict(tag=tag,reached=result['reached'],time=60. if not result['reached']else float(result['arrival_sim_s']),
                waiting_s=float(result['near_static_before_success_s']),counts=counts)
            if not 0<=rows[key]['time']<=60:raise RuntimeError('Arrival outside registered60s interval')
            sources += [dict(file=str(q),sha256=sha(q))for q in(result_path,qualification,d4_path,p)]
    required={(mode,task,repeat)for mode in MODES for task in TASKS for repeat in(1,2,3)}
    missing=required-set(rows)
    if missing:
        save(OUT/'STAT/pending.json',dict(complete=False,received=len(rows),required=108,
            missing=[dict(mode=m,case=t[0],scene=t[1],repeat=r)for m,t,r in sorted(missing)],
            comparative_statistics_computed=False))
        raise RuntimeError('All108 repeated inputs required before comparative statistics; received '+str(len(rows)))
    return rows,sources

def interval(values):return np.percentile(values,[2.5,97.5]).tolist()

def run():
    rows,sources=collect();rule=json.loads((OUT/'STAT/preregistration.json').read_text())
    if rule['bootstrap_seed']!=2026120726 or rule['bootstrap_replicates']!=10000:
        raise RuntimeError('Statistical registration changed')
    rng=np.random.RandomState(2026120726);N=10000;summary=[];comparisons=[]
    times={m:np.asarray([[rows[(m,t,r)]['time']for r in(1,2,3)]for t in TASKS])for m in MODES}
    for mode in MODES:
        windows=[rows[(mode,t,r)]for t in TASKS for r in(1,2,3)];arrivals=sum(w['reached']for w in windows)
        indices=rng.randint(27,size=(N,27));waiting=np.asarray([w['waiting_s']for w in windows])
        hit_rates={}
        for kind in('selected_sensor','any_sensor'):
            hits=np.asarray([w['counts'][kind]['hits']for w in windows]);den=np.asarray([w['counts'][kind]['observable']for w in windows]);censored=sum(w['counts'][kind]['censored']for w in windows)
            denominator=den[indices].sum(axis=1);valid=denominator>0
            rates=hits[indices].sum(axis=1)[valid]/denominator[valid]
            hit_rates[kind]=dict(hits=int(hits.sum()),observable=int(den.sum()),censored=censored,
                rate=None if den.sum()==0 else float(hits.sum()/den.sum()),CI95=None if not len(rates)else interval(rates),
                undefined_bootstrap_draws=int((~valid).sum()))
        summary.append(dict(mode=mode,arrived=arrivals,total=27,arrival_rate=arrivals/27,arrival_CI95=wilson(arrivals,27),
            task_median_time_s=np.median(times[mode],axis=1).tolist(),waiting_median_s=float(np.median(waiting)),
            waiting_CI95=interval(np.median(waiting[indices],axis=1)),seen_3s=hit_rates))
    for mode in('AV-R','AV-G','AV-RG'):
        base=np.median(times['F0L'],axis=1);other=np.median(times[mode],axis=1);ratio=other/base
        # Draw3 within every fixed task, independently for each mode. No
        # outer resampling of tasks and no change to not_reached=60s.
        ib=rng.randint(3,size=(N,9,3));io=rng.randint(3,size=(N,9,3))
        boot_base=np.median(times['F0L'][np.arange(9)[None,:,None],ib],axis=2)
        boot_other=np.median(times[mode][np.arange(9)[None,:,None],io],axis=2)
        geometric=np.exp(np.mean(np.log(boot_other/boot_base),axis=1))
        pairs=[(rows[('F0L',t,r)],rows[(mode,t,r)])for t in TASKS for r in(1,2,3)
            if rows[('F0L',t,r)]['reached']and rows[(mode,t,r)]['reached']]
        common=None if not pairs else float(np.median([b['time']for a,b in pairs])/np.median([a['time']for a,b in pairs]))
        comparisons.append(dict(primary=mode=='AV-R',baseline='F0L',ablation=mode,ratio_direction='ablation/F0L',
            per_task=[dict(case=t[0],scene=t[1],F0L_median=float(a),ablation_median=float(b),ratio=float(v))for t,a,b,v in zip(TASKS,base,other,ratio)],
            geometric_mean_ratio=float(np.exp(np.log(ratio).mean())),CI95=interval(geometric),
            Wilcoxon=signed_rank(base,other),common_arrival_pairs=len(pairs),common_arrival_median_ratio=common))
    save(OUT/'STAT/results.json',dict(complete=True,registration_sha256=sha(OUT/'STAT/preregistration.json'),
        source_sha256=sha(__file__),input_sources=sources,summary=summary,comparisons=comparisons))
    print('Registered four-mode statistics complete;108 inputs, no new experiment',flush=True)

if __name__=='__main__':run()
