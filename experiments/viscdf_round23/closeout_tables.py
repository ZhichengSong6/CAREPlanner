"""Offline reporting only: frozen candidate diagnostics, never model fitting.

TB1 is trajectory dependent. Its speed comparison is a declared finite
constant-command family, not a new speed-only decision table or certificate.
"""
import json
import numpy as np
from round23_common import OUT,OLD,save,sha
from tb1_materials import LINKS,bins,bin_speed,differences,speeds


def equivalent():
    from a1_oracle import Oracle
    from stock_compare_score import materials
    from tb1_measure import planned_origin
    from tb1_motion import Motion
    model=json.loads((OUT/'TB1/parameters.json').read_text())
    oracle=Oracle();parts,_=materials();motion=Motion()
    lever=np.asarray([model['lever_m'][l] for l in LINKS])
    allrows=[json.loads(p.read_text()) for p in sorted((OUT/'TB1/fit/trials').glob('*.json'))]
    moving=[r for r in allrows if np.max(abs(planned_origin(r)[1]))>.1]
    chosen=[moving[i] for i in np.linspace(0,len(moving)-1,32,dtype=int)]
    old=json.loads((OLD/'B3/r_comparison.json').read_text())['rows']
    empirical=[]
    for cohort in ('fit','validation1','validation2'):
        empirical.extend(json.loads(p.read_text()) for p in sorted((OUT/'TB1'/cohort/'features').glob('*.json')))
    rows=[];previous={0.:0.,.1:0.,.2:.1,.5:.2,1.:.5,2.:1.}
    for linkno,link in enumerate(LINKS):
        for target in (0.,.1,.2,.5,1.,2.):
            values=[];excluded={'joint_cap':0,'joint_limit':0,'unsupported_error_bin':0,'zero_direction':0}
            for row in chosen:
                q=np.asarray(row['state_at_decision'][1:8]);_,direction=planned_origin(row)
                actual=float(speeds(oracle,parts,q[None],direction[None],upper=False)[0,linkno])
                if target==0.:v=np.zeros(7)
                elif actual<1e-10:excluded['zero_direction']+=1;continue
                else:v=direction*(target/actual)
                if np.max(abs(v))>2.+1e-12:excluded['joint_cap']+=1;continue
                band=int(bins(bin_speed(lever,v[None]))[0,linkno]);e=model['e_m'][link][band]
                if e is None:excluded['unsupported_error_bin']+=1;continue
                prediction=motion.predict(q,v,0,0,[0],[v],latency_ns=model['latency_ns'])
                poses=prediction['q']
                if np.any(poses<oracle.limits[:,0]) or np.any(poses>oracle.limits[:,1]):excluded['joint_limit']+=1;continue
                displacement=float(differences(oracle,parts,np.repeat(poses[:1],len(poses),axis=0),poses)[:,linkno].max())
                values.append(dict(fit_index=row['index'],displacement_mm=1000*displacement,e_mm=1000*e,
                    equivalent_mm=1000*(.005+e+displacement),speed_error_bin_upper_mps=model['speed_upper_mps'][band]))
            observed=[r for r in empirical if (r['actual_origin_material_speed_mps'][linkno]<=1e-9 if target==0. else
                max(1e-9,previous[target])<r['actual_origin_material_speed_mps'][linkno]<=target)]
            match=next(r for r in old if r['link']==link and r['speed_mps']==target)
            rows.append(dict(**match,TB1_qualified=False,TB1_family_max_mm=None if not values else max(v['equivalent_mm'] for v in values),
                family_cases=len(values),excluded=excluded,family_rows=values,
                measured_speed_band_mps=[previous[target],target],measured_cases=len(observed),
                measured_max_stop_displacement_mm=None if not observed else 1000*max(r['measured_displacement_m'][linkno] for r in observed)))
        print('equivalent completed',link,flush=True)
    save(OUT/'TB1/equivalent_comparison.json',dict(parameter_sha256=sha(OUT/'TB1/parameters.json'),qualified=False,
        family='32 evenly indexed moving fit origins. At each measured q, rescale its planning-reference velocity direction to the requested directional material speed of the displayed link; hold that already-issued velocity through L, then the common TB1 discrete stop. State age zero. Joint caps, position limits and supported error bins enforced. Maximum over this finite family only; not a universal r(link,v).',
        fit_indices=[r['index'] for r in chosen],
        empirical_scope='Measured stop displacement maxima over all1260 physical fit/development/validation trials, grouped by actual directional material origin speed in the displayed band. These are not paired exact-speed matches to the diagnostic family.',rows=rows))


def aggregate_cf():
    results=[json.loads(p.read_text()) for p in sorted((OUT/'CF').glob('*/result.json'))]
    groups={}
    for result in results:
        for row in result['modes']:
            group='F0L' if row['mode']=='consumed' else row['mode']
            g=groups.setdefault(group,dict(windows=0,samples=0,duration_s=0.,raw_seconds=[0.,0.],tube_seconds=[0.,0.],segments=0,errors=0))
            g['windows']+=1;g['samples']+=row['checked_samples'];g['duration_s']+=row['duration_s'];g['segments']+=row['raw_possible_segments'];g['errors']+=len(result['errors'])
            for index in (0,1):
                g['raw_seconds'][index]+=row['duration_s']*row['raw_below_h_fraction_interval'][index]
                g['tube_seconds'][index]+=row['duration_s']*row['tube_below_h_fraction_interval'][index]
    for g in groups.values():
        g['raw_fraction']=[v/g['duration_s'] for v in g['raw_seconds']];g['tube_fraction']=[v/g['duration_s'] for v in g['tube_seconds']]
    save(OUT/'CF/aggregate.json',dict(TB1_qualified=False,parameter_sha256=sha(OUT/'TB1/parameters.json'),groups=groups,
        all_windows_evaluated=len(results)==18 and all(r['all_requested_samples_evaluated'] for r in results),
        distinction='Conservative predicted sweep/tube certification, not measured stopping collisions. Safe geometric lower bounds are capped at5mm. Old published-map scenarios are not guaranteed ordered bounds.'))


def measured_cf_speeds():
    from a1_oracle import Oracle
    from stock_compare_score import materials
    oracle=Oracle();parts,_=materials();all_speeds={}
    for file in sorted((OUT/'CF').glob('*/result.json')):
        result=json.loads(file.read_text());first=result['modes'][0]['mode']
        rows=json.loads((file.parent/(first+'_samples.json')).read_text())
        q=np.asarray([r['q'] for r in rows]);dq=np.asarray([r['dq'] for r in rows]);values=[]
        for begin in range(0,len(q),128):values.append(speeds(oracle,parts,q[begin:begin+128],dq[begin:begin+128],upper=False))
        values=np.concatenate(values);maximum=values.max(axis=1)
        group='F0L' if first=='consumed' else 'legacy';all_speeds.setdefault(group,[]).extend(maximum.tolist())
        modes=[]
        for mode in result['modes']:
            samples=rows if mode['mode']==first else json.loads((file.parent/(mode['mode']+'_samples.json')).read_text())
            if [r['t_ns'] for r in samples]!=[r['t_ns'] for r in rows]:raise RuntimeError('CF mode state scopes differ')
            selected=np.asarray([r['tube_lower_min_m']<.005 for r in samples])
            modes.append(dict(mode=mode['mode'],material_speed_percentiles_mps=np.percentile(maximum,[0,50,90,99,100]).tolist(),
                when_tube_not_certified_percentiles_mps=None if not selected.any() else np.percentile(maximum[selected],[0,50,90,99,100]).tolist()))
        save(file.parent/'measured_speed_summary.json',dict(modes=modes,
            definition='Directional material speed from each causally available measured q,dq (state age retained in CF sample).128 cylinder angles/six sphere axes; numerical directional estimate, not the geometric lever bound used to select e bins.',
            state_times_ns=[r['t_ns']-round(r['state_age_ms']*1e6) for r in rows]))
        print('CF measured speeds',file.parent.name,flush=True)
    save(OUT/'CF/measured_speed_aggregate.json',{name:dict(samples=len(v),percentiles_mps=np.percentile(v,[0,50,90,99,100]).tolist()) for name,v in all_speeds.items()})


if __name__=='__main__':
    import sys
    from exclusive_compute import allocation
    with allocation('offline closeout comparison tables',parallel_offline=True):
        aggregate_cf()
        if '--speeds' in sys.argv:measured_cf_speeds()
        else:equivalent()
