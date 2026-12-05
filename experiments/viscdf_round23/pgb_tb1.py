"""Offline P2 only: corrected reversible graph, TB1 h+e(0), serial witnesses.

The retained geometry/roadmap and native image-rule oracle are reused because
PGb explicitly asks for this P2 comparison. No ray oracle enters a task stack.
"""
import json
import os
from pathlib import Path
import sys
import numpy as np
import yaml
from round23_common import ROOT, OUT, STUDY, sha, save
ARCHIVE=ROOT/'.worktrees/online-planner-612'
sys.path[:0]=[str(ARCHIVE/'scripts'),str(ARCHIVE/'experiments/online_handoff_612')]
import round16_closure as closure
import round17_closure as cached
import round18_path_export as serial
from round18_batch_closure import run as batch
from audit_initial_prior import geometric_memberships
from compute_fixed_mount_mask import distance

LINKS=['link1','link2','link3','link4','wrist_link1','wrist_link2','wrist_link3']


def native_prior(model,q,radii):
    # The old diagnostic helper uses+1e-8, whereas F0's
    # visitPrimitiveProximity uses+1e-12. Two boundary cells change at q0.
    from audit_mount_envelope import replay
    poses=model.poses(model.geometry_by_link,q);mask=np.zeros(replay.N,bool)
    for solid in model.primitives:
        transform=poses[solid['link']][0]@solid['origin']
        gap=distance(solid,(replay.COORDS-transform[:3,3])@transform[:3,:3])
        mask|=gap<=radii.get(solid['link'],0.)+1e-12
    return mask


def run(all_links=False):
    tablefile=OUT/'TB1/parameters.json';table=json.loads(tablefile.read_text())
    receiptfile=OUT/'qualification/TB1.json'
    qualified=receiptfile.exists() and json.loads(receiptfile.read_text()).get('qualified') is True
    if not qualified and os.environ.get('CARE_PGB_UNQUALIFIED_CANDIDATE')!='true':
        raise RuntimeError('TB1 not qualified; explicitly mark a twice-failed candidate before offline-only use')
    folder=OUT/('PGb_TB1_all_links' if all_links else 'PGb_TB1');folder.mkdir(exist_ok=True)
    cachefolder=OUT/'PGb_TB1' if all_links else folder
    save(folder/'model_scope.json',dict(qualified=qualified,parameter_sha256=sha(tablefile),
        static_margin_m={l:.005+table['e_m'][l][0] for l in LINKS},
        VBC20mm_unchanged_online=True,coordinate_order=(['base_link']+LINKS if all_links else LINKS),
        search_scope='Offline P2 h versus h+e(0), as requested; this search does not relax the online F0 VBC requirement.'))
    # Redirect every generated artifact before constructing the offline model.
    closure.output=lambda root:cachefolder
    cached.stage=lambda root:cachefolder
    serial.stage=lambda root:folder
    model,variants,z=cached.source_inputs(ROOT);pool={k:z[k].copy() for k in z.files};z.close()
    model.r=np.array([0.]+[.005+table['e_m'][l][0] for l in LINKS])
    requirements=folder/'point_requirements.npz'
    if requirements.exists():
        with np.load(requirements) as data:
            if str(data['TB1_sha256'])!=sha(tablefile):raise RuntimeError('Wrong TB1 point cache')
            pool['reserve']=data['reserve'].copy();pool['valid']=(pool['valid']&1)|(data['valid']&2)
    else:
        reserve=[];valid=[]
        for start in range(0,len(pool['q']),512):
            h,r,v=model.requirements(pool['q'][start:start+512]);reserve.append(r);valid.append(v)
        pool['reserve']=np.vstack(reserve);v=np.concatenate(valid);pool['valid']=(pool['valid']&1)|(v&2)
        np.savez_compressed(requirements,reserve=pool['reserve'],valid=v,TB1_sha256=sha(tablefile))
    small=yaml.safe_load((ROOT/'outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml').read_text())['current_body_prior']['link_inflation_radius']
    big=yaml.safe_load((ROOT/'.runtime_tmp/c621_sources/phase_e/src/care_confidence_map/config/confidence_map_static_box_ray.yaml').read_text())['current_body_prior']['link_inflation_radius']
    edges={'h':{},'r0':{}}
    old=STUDY/'612_round17/p2/edge_cache_h.npz'
    if old.exists():
        with np.load(old) as data:edges['h']={tuple(map(int,k)):(b.copy(),bool(v)) for k,b,v in zip(data['keys'],data['bits'],data['valid'])}
    # r0 edges must be recomputed for TB1, never inherited from B0/B1/B2.
    retained=json.loads((folder/'trials.json').read_text()) if (folder/'trials.json').exists() else []
    trials=[]
    def one(name,radii):
        prior=native_prior(model.geom,model.q0,radii)|variants['P291']
        save(folder/'priors'/(name+'.json'),dict(radii_m=radii,cells=int(prior.sum()),ids=np.flatnonzero(prior).tolist(),TB1_sha256=sha(tablefile)))
        # An identical set of initial FREE cells gives exactly the same P2
        # problem: radii are used only to construct this set. Reuse a complete
        # serial witness, never an optimistic batch-only result. This also
        # resumes interrupted offline coordinate descent without repeating it.
        for previous in retained+trials:
            source=folder/'priors'/(previous['name']+'.json')
            saved=json.loads(source.read_text()) if source.exists() else None
            if saved and saved['radii_m']==previous['radii_m'] and saved['TB1_sha256']==sha(tablefile) and saved['ids']==np.flatnonzero(prior).tolist():
                import copy
                result=copy.deepcopy(previous);result.update(name=name,radii_m=radii,
                    identical_prior_reuse=dict(source=previous['name'],source_sha256=sha(source)))
                trials.append(result);save(folder/'trials.json',trials)
                print('PGb identical prior reuse',name,'from',previous['name'],result['cells'],flush=True)
                return result
        model.out=folder/'p2/uniform_batch';model.out.mkdir(parents=True,exist_ok=True)
        # r0=h+e(0) is pointwise stronger than h. Its positive serial
        # witness can be independently rechecked under h. A negative r0
        # candidate cannot pass the two-margin shrink criterion, regardless
        # of a separate h search; retain that fact as SKIPPED, never as a
        # fabricated h-negative. The four alpha probes retain both searches.
        for mode in ('r0','h'):
            target=folder/'p2/uniform_paths'/(name+'_'+mode)
            if not (target/'result.json').exists():
                strong=folder/'p2/uniform_paths'/(name+'_r0')
                if mode=='h' and (strong/'result.json').exists():
                    strong_result=json.loads((strong/'result.json').read_text())
                    if strong_result['arrived']:
                        from pgb_witness_reuse import replay
                        reused=replay(model,pool,prior,mode,strong,target,name,edges[mode])
                        if reused is None:raise RuntimeError('Stronger-margin witness failed weaker-margin recheck')
                        print('PGb h rechecked from current stronger r0 witness',name,flush=True)
                        continue
                    if not name.startswith('TB1_alpha'):
                        save(target/'result.json',dict(variant=name,mode=mode,arrived=None,
                            skipped='The stronger r0 probe failed, so this shrink cannot pass both margins; no h-negative claim.',
                            stronger_result_sha256=sha(strong/'result.json')))
                        continue
                donors=[r for r in trials if r['modes'][mode]['arrived']]
                if donors:
                    from pgb_witness_reuse import replay
                    previous=donors[-1]['modes'][mode]
                    donor=folder/'p2/uniform_paths'/(previous['variant']+'_'+mode)
                    if (donor/'path.npz').exists():
                        reused=replay(model,pool,prior,mode,donor,target,name,edges[mode])
                        if reused is not None:
                            print('PGb revalidated serial witness',name,mode,'from',previous['variant'],flush=True)
                            continue
            batch(model,pool,name,prior,mode,shared_edge_cache=edges[mode])
            serial.run(ROOT,{name:prior},modes=(mode,),source_override=(model,dict(variants),pool),edge_cache_override=edges)
        modes={m:json.loads((folder/'p2/uniform_paths'/(name+'_'+m)/'result.json').read_text()) for m in ('h','r0')}
        result=dict(name=name,radii_m=radii,cells=int(prior.sum()),modes=modes,both=all(x['arrived'] for x in modes.values()))
        trials.append(result);save(folder/'trials.json',trials)
        print('PGb',name,result['cells'],{m:x['arrived'] for m,x in modes.items()},flush=True)
        return result
    radii_table={}
    def row(name,r):radii_table[name]=dict(radii_m=dict(r),cells=int((native_prior(model.geom,model.q0,r)|variants['P291']).sum()))
    native_big=native_prior(model.geom,model.q0,big)|variants['P291']
    if not np.array_equal(native_big,variants['P1227']):raise RuntimeError('Native1e-12 prior does not match retained exact1227 cells')
    save(folder/'native_prior_selfcheck.json',dict(passed=True,cells=int(native_big.sum()),tolerance_m=1e-12,
        geometric_helper_tolerance_m=1e-8,extra_cells_in_old_helper=np.flatnonzero((geometric_memberships(model.geom,model.q0,big)[1]|variants['P291'])&~native_big).tolist()))
    row('291',small);row('1227',big);choices=[]
    for a in (.25,.5,.75,1.):
        r={l:small.get(l,0.)+a*(big.get(l,0.)-small.get(l,0.)) for l in model.geom.geometry_by_link}
        row('alpha'+str(a),r);choices.append(one('TB1_alpha'+str(a),r))
    # Historical old-table results are comparisons, never decision authority.
    oldpg=STUDY/'612_round21/pg/old'
    for name,file in [('old765',oldpg/'PG_star.json'),('old798',oldpg/'greedy.json')]:
        if not file.exists():continue
        data=json.loads(file.read_text())
        if isinstance(data,list):
            matches=[r for r in data if r['cells']==798]
            if not matches:continue
            data=matches[0]
        radii_table[name]=dict(radii_m=data['radii_m'],cells=data['cells'],comparison_only=True)
    good=[x for x in choices if x['both']]
    if not good:
        save(folder/'radii_comparison.json',radii_table)
        save(folder/'result.json',dict(PG_star=None,reason='No alpha, including1.0, has both h and TB1h_plus_e0 serial witness',
            scope='Finite corrected reversible PRM; not an impossibility proof',TB1_sha256=sha(tablefile)))
        return
    initial=min(good,key=lambda r:r['cells']);runs=[]
    coordinates=['base_link']+LINKS if all_links else LINKS
    for reverse in (False,True):
        r=dict(initial['radii_m']);steps=[]
        for link in (coordinates[::-1] if reverse else coordinates):
            n=0
            while r[link]>small[link]+1e-10:
                proposal=dict(r);proposal[link]=max(small[link],r[link]-.025)
                trial=one(('reverse_' if reverse else 'forward_')+link+'_'+str(n),proposal)
                steps.append(dict(link=link,radius=proposal[link],passed=trial['both'],cells=trial['cells']))
                if not trial['both']:break
                r=proposal;n+=1
        prior=native_prior(model.geom,model.q0,r)|variants['P291']
        runs.append(dict(reverse=reverse,radii_m=r,cells=int(prior.sum()),ids=np.flatnonzero(prior).tolist(),steps=steps))
        save(folder/'greedy.json',runs)
    best=min(runs,key=lambda r:r['cells']);row('PG_star_TB1',best['radii_m']);save(folder/'radii_comparison.json',radii_table)
    save(folder/'result.json',dict(PG_star=best,TB1_sha256=sha(tablefile),scope='Coordinate-wise25mm shrink, two orders on declared finite P2 graph'))


if __name__=='__main__':
    os.environ['CARE_ROUND18_P2']='true'
    from exclusive_compute import allocation
    with allocation('offline TB1 prior search',parallel_offline=True):run(all_links=os.environ.get('CARE_PGB_ALL_LINKS')=='true')
