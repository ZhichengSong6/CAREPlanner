"""Administrative closeout from finished receipts; never starts a computation/window."""
import datetime,re,subprocess
from round26_common import *

def stamp(ns):return datetime.datetime.fromtimestamp(ns/1e9,datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')

def run():
    protocol=json.loads((OUT/'protocol.json').read_text());start=protocol['received_wall_ns'];records=[]
    for line in (DISK/'every_2s.jsonl').open():
        m=re.search(r'"wall_ns"\s*:\s*(\d+)',line)
        if m and int(m[1])>=start:records.append(json.loads(line))
    latest=json.loads((DISK/'live.json').read_text())
    disk=dict(begin_first_sample_bytes=records[0]['project_upper_bytes'],peak_upper_bytes=max(r['project_upper_bytes']for r in records if r.get('project_upper_bytes')is not None),
        end_upper_bytes=latest['project_upper_bytes'],max_heartbeat_gap_s=max((r.get('record_gap_s',0.)or 0.)for r in records),
        whole_scan_max_age_s=max((r.get('whole_scan_age_s',0.)or 0.)for r in records),samples=len(records),reserve_now_pass=latest['project_upper_bytes']+14e9<=100e9)
    starts={r['tag']:r for r in map(json.loads,(OUT/'SMOKE/attempts_started.jsonl').read_text().splitlines())};smokes=[]
    for f in sorted((OUT/'windows').glob('c638sm*/smoke_result.json')):
        r=json.loads(f.read_text());v=json.loads((f.parent/'prearm_independent_review.json').read_text())
        smokes.append(dict(tag=r['tag'],mode=r['mode'],scene=r['scene'],began=stamp(r.get('began_wall_ns')or starts[r['tag']]['wall_ns']),
            began_scope='Trace-parent start'if r.get('began_wall_ns')else'Attempt registration; original parent failed before complete receipt',
            ended=stamp(r.get('ended_wall_ns')or r.get('wall_ns')or f.stat().st_mtime_ns),qualified=r['qualified'],
            arm=r['benchmark_arm_count'],motion=r['planner_motion_commands'],d_min_mm=v['d_min_m']*1000,contacts=v['contacts']))
    assert len(smokes)==5 and all(r['arm']==0 and r['motion']==0 and r['contacts']==0 and r['d_min_mm']>=5 for r in smokes)
    deps=json.loads((OUT/'DEPS/actual_opened_inputs.json').read_text());pkg=json.loads((OUT/'PKG/v1/manifest.json').read_text())
    assert pkg['source_sha256']==sha(WORKTREE/'experiments/viscdf_round30/package28.py')
    for r in pkg['outputs']:assert sha(r['file'])==r['sha256']
    save(OUT/'qualification/PKG.json',dict(qualified=True,available_tables_recomputed=14,manifest_sha256=sha(OUT/'PKG/v1/manifest.json'),missing_experiments=pkg['missing'],whole_round_complete=False))
    gates=[dict(condition='GEN-dev通过',passed=False,note='0/10'),dict(condition='EtP合格',passed=False,note='仅离线回放通过，未彩排'),
        dict(condition='AV两组彩排通过',passed=False,note='0/2'),dict(condition='全部部署自检通过',passed=False,note='0/16'),
        dict(condition='无接触',passed=True,note='五次无发车自检接触0'),dict(condition='方案冻结并追加EtP合格版本',passed=False,note='方案冻结且用户确认；无EtP合格版本'),
        dict(condition='发车空间预留',passed=disk['reserve_now_pass'],note='回报时静态检查；未发车')]
    save(OUT/'GATE/test.json',dict(qualified=False,wall_ns=time.time_ns(),conditions=gates,scope='P0 line stop independently binding; no launches'))
    save(OUT/'DEPS/current_round_retention.json',dict(authority='Round28 actual dependencies and all new data retained',
        protected_prefixes=[str(OUT),str(TMP),str(WORKTREE/'experiments/viscdf_round30'),str(WORKTREE/'experiments/etp_round28')]+[json.loads((OUT/'windows'/r['tag']/'prepared.json').read_text())['folder']for r in smokes],
        actual_open_whitelist=str(OUT/'DEPS/whitelist_extension.json'),actual_open_whitelist_sha256=sha(OUT/'DEPS/whitelist_extension.json'),
        EtP_current_tree=json.loads((OUT/'c/native_EtP_v13.json').read_text())['source_tree'],no_deletions_this_round=True))
    assert sha(STUDY/'612_round21/safety/user_confirmed_stop.json')=='38f28ba3045762e6336210b52c949917190d978e1fe3c0ed119a6e05da81a74a'
    dev=[{k:r[k]for k in('index','case','category')}for r in json.loads((OUT/'GEN/final_manifest.json').read_text())['scenes']if r['split']=='development']
    p0=json.loads((OUT/'P0/line_stop.json').read_text());p2=OUT/'ETP/receipt_rule.json';p3=OUT/'SPD/plan.json'
    phases=dict(P0=[stamp(start),stamp(p0['wall_ns'])],P1=None,P2_offline=[stamp(json.loads(p2.read_text())['wall_ns']),stamp(max((OUT/'ETP/replay/result_v13.json').stat().st_mtime_ns,(OUT/'ETP/audits/v13.json').stat().st_mtime_ns))],
        P3=[stamp(json.loads(p3.read_text())['wall_ns']),stamp((OUT/'SPD/results.json').stat().st_mtime_ns)],P4=None,P5=None,
        P6=dict(last_successful_rebuild_end=stamp(pkg['wall_ns']),start_scope='Includes integration fixes; see retained reconstruction logs'))
    value=dict(report_wall=stamp(time.time_ns()),started=stamp(start),elapsed_s=(time.time_ns()-start)/1e9,phases=phases,disk=disk,smokes=smokes,development=dev,
        formal=0,nonformal=0,smoke_attempts=5,deploy_profiles_qualified=0,dependency_paths_versions=deps['logical_path_version_count'],
        dependency_logical_bytes=deps['logical_bytes'],dependency_unique_allocated_bytes=deps['unique_existing_allocated_bytes'],dependency_missing=deps['missing_static'],
        dependency_unresolved=sum(p['unresolved_successes']for p in deps['profiles']),pkg_outputs=pkg['outputs'],pkg_inputs=len(pkg['inputs']),PKG_sha256=sha(OUT/'PKG/v1/manifest.json'),
        order_sha256=sha(OUT/'PREREG/test_order.json'),analysis_contract_sha256=sha(OUT/'PREREG/analysis_contract.json'),EtP_v13_sha256=sha(OUT/'c/native_EtP_v13.json'),gates=gates,
        user_confirmations_sha256=sha(OUT/'DR/user_confirmed_analysis_and_stop_scope.json'),branch=subprocess.check_output(['git','branch','--show-current'],cwd=WORKTREE,text=True).strip(),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip())
    save(OUT/'closeout.json',value)
    print(json.dumps({k:v for k,v in value.items()if k!='pkg_outputs'},ensure_ascii=False,indent=2))

if __name__=='__main__':run()
