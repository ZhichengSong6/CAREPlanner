"""Rebuild the v6 tables from immutable historical checks and Round33 evidence."""
import argparse
import time
from pathlib import Path
from common33 import OUT, R32, STUDY, read, save, sha

PACKAGE=OUT/'PKG/v6'
V5=R32/'PKG/v5/manifest.json'
PROOF=OUT/'DK/recheck/after/completed.json'
CATEGORIES={
 'round32_closeout': 'DR/round32_closeout.json',
 'escape_replay': 'DR/escape_review.json',
 'free_cell_attribution': 'SAFE/free_attribution.json',
 'real_geometry_clearance': 'SAFE/physical_clearance_libfcl.json',
 'safety_overlay_decision': 'SAFE/decision.json',
 'disk_account': 'DK/storage_account.json',
 'development_corridors': 'MR/development_widest.json',
 'narrow_corridor_rejections': 'MR/rejection_replay.json',
 'held_ray_sampling': 'MR/ray_sampling.json',
 'map_cost': 'MR/retessellated_map_cost.json',
 'gcdf_query_cost': 'MR/gcdf_batch_cost.json',
 'v1_coverage': 'MR/lattice_coverage.json',
 'test_corridor_bands_only': 'MR/test_aggregate.json',
 'etp_v14_gain_replay': 'ETP/native/replay.json',
 'published_timing_coverage': 'TIMING/retained_source_coverage.json',
}
REMAINDER=(
 'Live deployment selfchecks and the 04 rehearsal were blocked by disk reserve. Static checks are separate.',
 'EtP v14 actual deployment, four validity-checked windows and NOLEAK.',
 'True end-to-end fine map replay from raw rays during a moving approved window.',
 'Full publisher-to-result wall time where the original bundle publisher did not log timestamps.',
)


def decision_table():
    widest=OUT/'MR/development_widest.json'
    corridors=read(widest)['rows'] if widest.exists() else []
    names={6,19,26,39}
    comparison=[r for r in corridors if r['scene'] in names]
    replay=read(OUT/'MR/rejection_replay.json')['counts']
    ray=read(OUT/'MR/ray_sampling.json')['rows']
    coverage=read(OUT/'MR/lattice_coverage.json')
    needs=[
      dict(direction='2.5 cm 地图',lower_bounds_mm={r['scene']:None if r['rounds'][1]['best_lower_m'] is None
                    else r['rounds'][1]['best_lower_m']*1000 for r in comparison},
           replay=replay,voxels=coverage['workspace_fine'],sampling=ray[1:],
           change='地图，射线采样，目标守卫半径，加上先验与22格掩码的物理对应。V25仍独立决定。'),
      dict(direction='5 cm 地图 + 按通道余量认证',lower_bounds_mm={r['scene']:None if r['rounds'][0]['best_lower_m'] is None
                    else r['rounds'][0]['best_lower_m']*1000 for r in comparison},
           replay=None,voxels=coverage['workspace_coarse'],sampling=ray[:1],
           change='生成器认证余量、开发场景。测试集重生成另行批准。'),
      dict(direction='维持现状',replay=None,voxels=coverage['workspace_coarse'],
           change='论文报告困难场景的到达局限。')]
    ref=read(R32/'P1/reference_facts.json')['rows']
    runs={}
    for rn in (23,26,29):
        directory=STUDY/('viscdf_round'+str(rn))/'windows'
        for f in directory.glob('*/result.json'):
            r=read(f)
            if r.get('stack')!='F0L' or not r.get('valid'):
                continue
            if rn==26 and not f.parent.name.startswith('c636fl'):
                continue
            if rn==29 and not r.get('generated_scene_index'):
                continue
            ident=r.get('generated_scene_index') or 'old-'+r['scene']+'-'+r['case']
            runs.setdefault(ident,[]).append(dict(tag=f.parent.name,reached=r['reached'],round=rn))
    for w in ref:
        ident=w['scene'] or 'old-'+w['layout']+'-'+w['case']
        runs.setdefault(ident,[]).append(dict(tag=w['tag'],reached=w['reached'],round=32))
    rows=[]
    for record in corridors:
        ident=record['scene']
        available=runs.get(ident,[])
        clearance=record['rounds'][0]['best_lower_m']
        rows.append(dict(scene=ident,n=len(available),reached=sum(x['reached'] for x in available),
                         coarse_best_lower_mm=None if clearance is None else clearance*1000,runs=available))
    return dict(rows=needs,coarse_channel_vs_F0L=rows,no_automatic_online_change=True,
        limits='The replay is perfect-map sampled acceptance only. PRM outputs certified route lower bounds, not global maximum width. A 25 mm spatial resampling does not fix mistaken FREE labels by itself.')


def run(rebuild=False):
    if rebuild:
        from recheck_v5 import run as replay
        label='one_command_'+str(time.time_ns())
        replay(label)
        proof=OUT/'DK/recheck'/label/'completed.json'
    else:
        proof=PROOF
    old=read(V5)
    checked=read(proof)
    if not checked['qualified'] or checked['equal']!=66 or checked['original_manifest_sha256']!=sha(V5):
        raise RuntimeError('Verified 66-table exact replay required')
    result=[]
    for item in old['outputs']:
        path=Path(item['file'])
        destination=PACKAGE/'v5'/path.relative_to(V5.parent)
        save(destination,read(path))
        if sha(destination)!=item['sha256']:
            raise RuntimeError('Preserved scientific table changed '+item['name'])
        result.append(dict(name='v5/'+item['name'],file=str(destination),sha256=sha(destination)))

    inputs={str(proof):sha(proof),str(V5):sha(V5)}
    missing=[]
    for name,rel in CATEGORIES.items():
        path=OUT/rel
        if not path.exists():
            missing.append(name)
            continue
        content=read(path)
        destination=PACKAGE/(name+'.json')
        save(destination,content)
        inputs[str(path)]=sha(path)
        result.append(dict(name=name,file=str(destination),sha256=sha(destination)))
    paths=[OUT/x for x in ('MR/rejection_replay.json','MR/ray_sampling.json','MR/lattice_coverage.json')]
    if all(path.exists() for path in paths):
        dest=PACKAGE/'map_direction_decision.json'
        save(dest,decision_table())
        result.append(dict(name='map_direction_decision',file=str(dest),sha256=sha(dest)))
    manifest=PACKAGE/'manifest.json'
    save(manifest,dict(version='v6',tables=result,inputs=inputs,original_equal=66,
         missing_tables=missing,limitations=list(REMAINDER),missing_marked_not_zero=True,
         test_report_scope='Aggregate bins only, if complete',offline_only=True,rebuild_script=__file__))
    print('PAPER_V6',len(result),len(missing),sha(manifest),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--fresh',action='store_true')
    run(args.parse_args().fresh)
