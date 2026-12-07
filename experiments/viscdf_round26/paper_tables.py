"""Retained-data-only paper tables. Never loads a model or launches a trial.

Historical latency summaries are explicitly aggregate inputs: the original
individual timing samples were not saved, so percentiles cannot be remeasured
or independently regenerated here. Accuracy, VQ summaries and window statistics
are recomputed from their retained per-sample/per-window inputs.
"""
import argparse,ast,csv,contextlib,io,types,zipfile
from collections import Counter
import numpy as np
from round26_common import *


def rows(path):
    with Path(path).open()as f:return list(csv.DictReader(f))


class Package:
    def __init__(self):self.inputs={};self.tables=[];self.folder=OUT/'PKG/v0'
    def source(self,path):
        path=Path(path);self.inputs[str(path)]=dict(file=str(path),sha256=sha(path));return path
    def table(self,name,value,verification):
        path=self.folder/(name+'.json');save(path,value)
        self.tables.append(dict(name=name,file=str(path),sha256=sha(path),verification=verification))


def functions(path,names,namespace):
    tree=ast.parse(Path(path).read_text())
    selected=[node for node in tree.body if isinstance(node,ast.FunctionDef)and node.name in names]
    if {node.name for node in selected}!=set(names):raise RuntimeError('Historical function identity missing')
    module=ast.Module(body=selected,type_ignores=[])
    exec(compile(module,str(path),'exec'),namespace)
    return namespace


def accuracy(pkg):
    # Compile the original pure table functions only: no torch, FK, ray query,
    # label generation, sampling or model evaluation is imported/executed.
    implementation=pkg.source(WORKTREE/'experiments/viscdf_round22/a1_evaluate.py')
    captured={};scratch=pkg.folder/'accuracy_work'
    ns=dict(np=np,csv=csv,Counter=Counter,OUT=scratch,
        HEADS=['union']+['S'+str(i)for i in range(8)],
        save=lambda path,value:captured.update({str(path):value}))
    functions(implementation,('stats','with_union','tables'),ns)
    report=[];mismatches=[]
    for dataset in('D1','D2'):
        file=pkg.source(R22/'A1'/dataset/'pairs.npz')
        with np.load(file)as z:data={k:z[k]for k in z.files}
        target=scratch/'A1'/dataset;target.mkdir(parents=True,exist_ok=True)
        ns['tables'](dataset,data)
        computed=rows(target/'metrics.csv');reference=rows(pkg.source(R22/'A1'/dataset/'metrics.csv'))
        if len(computed)!=len(reference):raise RuntimeError('Accuracy table row count changed')
        for a,b in zip(computed,reference):
            for key in a:
                if a[key]==b[key]:continue
                try:equal=np.isclose(float(a[key]),float(b[key]),rtol=0,atol=1e-12)
                except ValueError:equal=False
                if not equal:mismatches.append(dict(dataset=dataset,column=key,actual=a[key],reference=b[key],identity={k:a[k]for k in('head','oracle','group')}))
        # Independently check round23 overall O1/O2/O3, including V0 union.
        ladder=rows(pkg.source(R23/'A1prime/metrics.csv'))
        for a in computed:
            if a['group']!='all':continue
            model='V1'if a['model']=='R1'else'V0'
            hits=[b for b in ladder if b['dataset']==dataset and b['model']==model and b['head']==a['head']and b['oracle']==a['oracle']]
            if len(hits)!=1:raise RuntimeError('Round23 metric binding not unique')
            for key in('n','visible','tp','fp','fn','agreement','precision','recall'):
                if a[key]==hits[0][key]:continue
                if not np.isclose(float(a[key]),float(hits[0][key]),rtol=0,atol=1e-12):
                    mismatches.append(dict(dataset=dataset,column=key,round22=a[key],round23=hits[0][key]))
        selected=[r for r in computed if r['group']=='all'or r['group'].startswith('depth_')]
        report+=selected
    if mismatches:
        save(pkg.folder/'accuracy_mismatches.json',mismatches)
        raise RuntimeError('Retained accuracy tables differ from historical report')
    pkg.table('accuracy_O1_O2_O3_by_head_distance',report,
        dict(all_round22_metrics_rows_recomputed=True,round23_overall_cross_check=True,mismatches=0,model_forward_calls=0))


def latency(pkg):
    old=json.loads(pkg.source(R22/'A1/latency.json').read_text())
    result=[]
    for model,batches in old['measurements'].items():
        for batch,values in batches.items():result.append(dict(source='round22_CPU_MKL',model=model,batch=int(batch),**values))
    analytic=json.loads(pkg.source(R25/'AP/results.json').read_text())
    for window in analytic['windows']:
        result.append(dict(source='round24_recorded_analytic_queries',tag=window['tag'],model='analytic',
            repeats=window['queries'],p50_ms=window['recorded_query_ms_p50'],p99_ms=window['recorded_query_ms_p99']))
    # These values are retained measurements, not a new timing run. In
    # particular, never invent O3 single-query latencies from search times.
    pkg.table('query_latency',dict(rows=result,environment={k:old[k]for k in('threads','interop_threads','mkl_available','torch','cpuinfo')},
        O3_query_latency=None,O3_scope='Search/candidate wall intervals are retained separately; no retained isolated O3 query benchmark is inferred.',
        limitation='Round22 stored percentile aggregates but not1000 individual timing samples. Values copied exactly from hashed original aggregates; no independent percentile recomputation or new experiment.'),
        dict(aggregate_input_reused=True,original_individual_timing_samples_available=False,new_timing_experiments=0))
    pkg.table('analytic_search_profile',dict(searches=analytic['searches'],
        exclusive_time_summary=analytic['exclusive_time_summary'],gradient_zero_fraction=analytic['gradient_zero_fraction']),
        dict(source='Retained per-query/profile records; no profiling repeated'))


def quality(pkg):
    source=pkg.source(WORKTREE/'experiments/viscdf_round25/summarize_view_quality.py')
    original=json.loads(pkg.source(R25/'VQ/summary.json').read_text());captured={}
    # Redirect only the writer. Every historical reader remains bound to R25.
    def record(path,value):captured[str(path)]=value
    ns=dict(np=np,json=json,OUT=R25,save=record,
        METRICS=['target_any_fraction','target_selected_fraction','unknown_visible','joint_distance_rad','early_half_target_any_fraction','wall_s','failure'])
    functions(source,('entry','run'),ns)
    states=json.loads(pkg.source(R25/'VQ/states.json').read_text())
    for state in states['rows']:
        if not state['restorable']:continue
        for name in['V.json','A.json']+['R_%d.json'%s for s in range(2026120648,2026120653)]:
            pkg.source(R25/'VQ/proposals'/state['id']/name)
    with contextlib.redirect_stdout(io.StringIO()):ns['run']()
    rebuilt=captured[str(R25/'VQ/summary.json')]
    if rebuilt!=original:raise RuntimeError('VQ retained proposal summary differs from original')
    pkg.table('view_quality',rebuilt,dict(per_state_inputs_recomputed=True,window_cluster_bootstrap_recomputed=True,
        exact_original_JSON_value_equality=True,new_ray_queries=0,missing_primary_states=rebuilt['missing_primary_states']))


def legacy_frozen_windows(pkg):
    """Actual round22 F0 runs predate producer-based launch classification."""
    registration=json.loads(pkg.source(R22/'windows/preregistration.json').read_text())
    expected={i:r for i,r in enumerate(registration['rows'])if r.get('stack')=='F0'and r.get('group')=='f0'and r.get('kind')=='main'}
    ledger=[json.loads(line)for line in pkg.source(R22/'windows/starts.jsonl').read_text().splitlines()]
    native_manifest=pkg.source(R22/'c/native_F0.json');found={};result=[]
    for path in sorted((R22/'windows').glob('*/result.json')):
        folder=path.parent;row=json.loads(pkg.source(path).read_text())
        prepared=json.loads(pkg.source(folder/'prepared.json').read_text());index=prepared['index']
        if index not in expected:raise RuntimeError('Unregistered completed legacy window')
        plan=expected[index];starts=[r for r in ledger if r['tag']==folder.name]
        if len(starts)!=1 or starts[0]['index']!=index or prepared['native_manifest_sha256']!=sha(native_manifest):
            raise RuntimeError('Legacy F0 start/build binding differs')
        if index in found or any(row[k]!=plan[k]for k in('case','stack','scene')):
            raise RuntimeError('Legacy F0 task identity differs')
        clock=row['clock']
        if not row['valid']or clock['clock_domain']!='sim'or clock['arm_clock_ns']<=0 or clock['cutoff_ros_ns']-clock['arm_clock_ns']!=60_000_000_000:
            raise RuntimeError('Legacy actual60s measured arm evidence missing')
        native=json.loads(pkg.source(row['native_summary_path']).read_text())
        if bool(native['task_success'])!=row['reached']:raise RuntimeError('Legacy native arrival differs')
        pkg.source(folder/'native_original.zip')
        with np.load(pkg.source(folder/'physical_distances.npz'))as z:
            minimum=max(0.,float(z['distance_signed_m'].min()))
        if minimum!=row['d_min_m']:raise RuntimeError('Legacy retained1ms minimum differs')
        found[index]=folder.name
        result.append(dict(round=22,tag=folder.name,reached=row['reached'],d_min_m=minimum,
            contacts=row['moving_contact_frames'],continuations=row['original_continuations'],
            valid=row['valid'],safe=row['safety_pass'],
            verification='Retained1ms distance minimum recomputed; original frozen F0 contact/continuation scores retained. No producer log was added retroactively.',
            classification_scope='Original main/F0 preregistration + exact start ledger index/tag + native build SHA + measured60s arm clock. No historical launch-classification file exists.',
            continuation_evidence_scope=row['stop_timing_scope']))
    if set(found)!=set(expected):raise RuntimeError('Missing planned legacy F0 completed window')
    return result


def completed_windows(pkg,verify_packets=False):
    legacy=legacy_frozen_windows(pkg)
    summary=list(legacy);retained=[];missing=[]
    # All actually formal recorded windows in rounds22..26 are listed. A
    # facility-excluded attempt remains listed separately, never silently lost.
    for root in(R22,R23,R24,R25,OUT):
        for path in sorted((root/'windows').glob('*/launch_classification.json')):
            classification=json.loads(pkg.source(path).read_text())
            if classification['category']!='formal':continue
            folder=path.parent;result=folder/'result.json'
            if not result.exists():
                partial=folder/'partial_review.json'
                if partial.exists():
                    retained.append(dict(tag=folder.name,formal_quota_charged=True,valid_window=False,review=json.loads(pkg.source(partial).read_text())))
                else:missing.append(dict(tag=folder.name,reason='No complete result or partial review'))
                continue
            row=json.loads(pkg.source(result).read_text())
            verification='Retained independently scored window minimum; distribution rebuilt here'
            round_number=int(root.name.replace('viscdf_round',''))
            from paper_bundle import package_path,replay
            packet=package_path(round_number,folder.name)
            physical=folder/'physical_distances.npz'
            if verify_packets and packet.exists():
                pkg.source(packet)
                receipt=replay(round_number,folder.name)
                actual=receipt['actual_recomputed_fields']
                for key in('d_min_m','moving_contact_frames','original_continuations'):
                    if actual[key]!=row[key]:raise RuntimeError('Paper safety result differs from current result')
                verification='Recomputed from verified paper packet arrays and complete emitter intervals'
            elif physical.exists():
                with np.load(pkg.source(physical))as z:minimum=max(0.,float(z['distance_signed_m'].min()))
                if minimum!=row['d_min_m']:raise RuntimeError('Retained1ms distance array differs')
                verification='Minimum recomputed from retained1ms signed-distance array'
            summary.append(dict(round=int(root.name.replace('viscdf_round','')),tag=folder.name,
                reached=row['reached'],d_min_m=row['d_min_m'],contacts=row['moving_contact_frames'],
                continuations=row['original_continuations'],valid=row['valid'],safe=row['safety_pass'],verification=verification))
    if len({(r['round'],r['tag'])for r in summary})!=len(summary):raise RuntimeError('Repeated safety census identity')
    pkg.table('formal_window_safety',dict(rows=summary,legacy_frozen_windows=len(legacy),facility_partial=retained,missing=missing,
        d_min_m_quantiles=None if not summary else np.percentile([r['d_min_m']for r in summary],[0,25,50,75,100]).tolist(),
        contacts=sum(r['contacts']for r in summary),continuations=sum(r['continuations']for r in summary),
        scope='One minimum per completed formal window, not pooled1ms samples; rehearsals excluded. Partial facility attempts shown separately, never arrival samples.'),
        dict(retained_result_input=True,full_paper_window_replay='Each normal round25/26 paper packet has a separately hashed exact-input replay receipt.'))


def run(historical_only=False):
    pkg=Package();pkg.folder.mkdir(parents=True,exist_ok=True)
    for path in(OUT/'protocol.json',OUT/'ORD/repeat_order.json',OUT/'STAT/preregistration.json',R22/'A1/model.json'):
        pkg.source(path)
    # Append-only narrative corrections retain the original packet/cause SHA;
    # actual D4 counts and all scientific outcomes remain unchanged.
    for path in sorted((OUT/'failure_cause_corrections').glob('*.json')):
        correction=json.loads(pkg.source(path).read_text())
        tag=correction['tag']
        if sha(OUT/'failure_causes'/(tag+'.json'))!=correction['original_cause_sha256']:
            raise RuntimeError('Original corrected attribution changed')
        if sha(OUT/'VisCDF_online'/tag/'D4.json')!=correction['D4_sha256']:
            raise RuntimeError('Attribution correction D4 binding changed')
    accuracy(pkg);latency(pkg);quality(pkg);completed_windows(pkg,verify_packets=not historical_only)
    if not historical_only:
        import statistics26
        statistics26.run()
        pkg.table('four_mode_statistics',json.loads(pkg.source(OUT/'STAT/results.json').read_text()),
            dict(recomputed_from_all108_windows=True,registration_sha256=sha(OUT/'STAT/preregistration.json')))
        for receipt in sorted((OUT/'private_diagnostics').glob('round*/*.json')):
            data=json.loads(pkg.source(receipt).read_text());archive=pkg.source(data['archive'])
            if not data['completed']or sha(archive)!=data['archive_sha256']:raise RuntimeError('Retained full map-query receipt archive changed')
    gen_complete=0
    for path in (OUT/'windows').glob('*/result.json'):
        value=json.loads(path.read_text())
        if value.get('generated_scene_index')is None:continue
        classification=path.parent/'launch_classification.json'
        qualification=path.parent/'record_qualification.json'
        if classification.exists()and qualification.exists()and value.get('valid')and value.get('safety_pass'):
            gen_complete+=int(json.loads(classification.read_text())['category']=='formal'and
                json.loads(qualification.read_text()).get('qualified',False))
    save(pkg.folder/'manifest.json',dict(complete=False,preliminary=historical_only,
        all_available_tables_recomputed=not historical_only,whole_round_completion_claimed=False,
        GEN_development_windows_complete=gen_complete,GEN_development_windows_required=10,
        implementation_sha256=sha(__file__),inputs=list(pkg.inputs.values()),outputs=pkg.tables,
        no_new_experiments=True,no_model_load=True,latency_aggregate_limitation_explicit=True,
        pending=(['All108 repeated windows/statistics; final safety census']if historical_only else[])+
            (['GEN development windows incomplete: %d/10; refresh the final safety census after collection'%gen_complete]if gen_complete<10 else[])+
            ['No retained isolated O3 query timing benchmark. Cannot fill that comparison under the no-new-experiments rule.'],
        scope='Historical-only mode never computes four-mode comparisons or claims whole-round completion.'))
    print('Paper tables',len(pkg.tables),'historical_only',historical_only,flush=True)


if __name__=='__main__':
    from host_control import paused_GEN
    parser=argparse.ArgumentParser();parser.add_argument('--historical-only',action='store_true');args=parser.parse_args()
    with paused_GEN('Paper tables retained-data replay; between task windows only'):
        with allocation('Round26 retained-data paper table replay'):run(args.historical_only)
