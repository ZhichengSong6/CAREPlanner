"""Export measured Round 13 diagnostics without promoting incomplete gates."""
import argparse,csv,json,math,subprocess
from pathlib import Path
from run_round8_regression import STUDY,load,save


def summary(root,checkout):
    directory=root/STUDY/'612_round13'
    records=[]
    for group in ('c','xf','route_diagnostic','xf_conditions'):
        for file in sorted((directory/group/'attempts').glob('*.json')):
            completed=[r for r in load(file) if r.get('rtf')]
            if not completed:continue
            row=completed[-1];tag=row['tag']
            native=load(root/'.runtime_tmp'/tag/'baseline/runs'/(tag+'.json'))
            ledger=directory/'ledger'/tag/'summary.json'
            physical=directory/'floor'/tag/(tag+'_summary.json')
            floor=load(physical) if physical.exists() else None
            motion_file=directory/'diagnostic_metrics'/tag/'dual_motion.json'
            if not motion_file.exists():motion_file=motion_file.with_name('independent_motion.json')
            motion=load(motion_file) if motion_file.exists() else {}
            audit=native.get('result',{})
            window=audit.get('benchmark_window',{});arm=window.get('start_ros_ns')
            pose=window.get('first_qualified_pose_ros_ns');rest=window.get('first_confirmed_terminal_rest_ros_ns')
            records.append(dict(group=row['group'],tag=tag,rtf=row['rtf'],
                release_eligible=False,diagnostic=True,arrival=row['strict_success'],
                final_error_cm=100*row['final_position_error_m'],validity_reason=row['reason'],
                near_static_sim_s=load(ledger)['total_near_static_sim_s'] if ledger.exists() else motion.get('M2_near_static_ros_s'),
                near_static_before_arrival_sim_s=motion.get('near_static_before_arrival_sim_s'),
                d_min_mm=1000*floor['d_min_m'] if floor else None,
                penetration_upper_mm=25-1000*floor['d_min_m']/math.sqrt(3) if floor else None,
                execution_negative_reports=audit.get('execution_vbc',{}).get('unsafe'),
                measured_below_h_frames=floor['below_h_frames'] if floor else None,
                commits=audit.get('commits'),
                moving_contact_frames=row.get('moving_contact_frames'),
                physics_ticks=row.get('physics_ticks'),expected_physics_ticks=row.get('expected_physics_ticks'),
                arrival_sim_s=(pose-arm)/1e9 if pose is not None and arm is not None else None,
                terminal_rest_sim_s=(rest-arm)/1e9 if rest is not None and arm is not None else None,
                prior_cells_note='1229 observed, not the requested 1227' if row['group']=='M1' else str(row.get('native_locked_prior_cells') or '291'),
                actual_mapper_ray_topic=row.get('actual_mapper_ray_topic'),
                cold_gate_records=len(row.get('initial_prior_records',[]))))
    save(directory/'window_results.json',records)
    with (directory/'window_results.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    ledgers=[load(p) for p in sorted((directory/'ledger').glob('*/summary.json'))]
    with (directory/'hold_ledger.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['tag','cause','sim_s','full_semantics_qualified'])
        writer.writeheader()
        for entry in ledgers:
            writer.writerows(dict(tag=entry['tag'],cause=cause,sim_s=seconds,full_semantics_qualified=False)
                             for cause,seconds in entry['exclusive_sim_s'].items())
    boxes=[load(p) for p in sorted((directory/'near_native_join_complete').glob('*native_guard.json'))]
    conflicts=load(directory/'qp_conflicts.json')
    cohort_summary=[]
    for group in sorted(set(r['group'] for r in records)):
        rows=[r for r in records if r['group']==group]
        cohort_summary.append(dict(group=group,completed_windows=len(rows),arrivals=sum(bool(r['arrival']) for r in rows),
            rtf_range=[min(r['rtf'] for r in rows),max(r['rtf'] for r in rows)],
            note='All are diagnostic; M1 has a prior-count mismatch. XF1 rows without a cold gate are not matched controls.'))
    report=dict(
        cohort_summary=cohort_summary,
        status='partial_not_released',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=checkout,text=True).strip(),
        baseline_commit='d38ac71',windows=records,
        findings=[
            'The finite-only live route hint gate is present in the deployed 612 source. The opt-in all-free path is implemented.',
            'All three representative native ray-packet replays match hint FREE cells exactly, including occupied precedence and measured-self-return endpoint behavior.',
            'Each archived infeasible QP has a replayable deletion-minimal conflicting subsystem without a CDF row. Three include material-speed caps and variable lower bounds; one includes acceleration/box bounds. This does not enumerate all alternative IISs.',
            'All six newly retained max-iteration QPs are also LP-infeasible, with conflicting subsystems in material-speed caps or acceleration/box bounds and no CDF row.',
            'The evidence is insufficient to trigger the additional-UNKNOWN-margin recovery condition. The unified margin and occupied constraints are unchanged.',
            'M0L and repaired-clock XF both observed zero arrivals in three windows. All are below the RTF release gate. Requested XF1/XF2/frozen-B1 conditional controls remain outstanding.',
            'The all-free plus request-recovery empty-world diagnostic also failed to arrive. Its measured d_min is 20.1501 mm, while native audit produced four monitor_infeasible reports; no safety pass is claimed.',
            'G box-interior cell centers are not FREE in the native measurements. Some intersecting boundary voxels are FREE with centers outside the box, which must not be described as measured solid penetration.',
            'Later G static cases rebuilt 299 prior cells after physical posture changed, so these are not three matched 291-prior release checks.',
        ],
        gates=dict(
            unit_tests=dict(passed=12,evidence='verification/unit_tests.log',scope='pure route, default-off recording, rendering, finite-too-close, ray-evidence and minimal-conflict checks'),
            disabled_native_map_replay=load(directory/'disabled_map_replay/byte_replay.json'),
            C_native_hint_replay=load(directory/'hint_native_independent/hint_native_replay.json'),
            A_numeric_conservation=all(r['numeric_conservation_pass'] for r in ledgers),
            K1_full_semantics=False,
            G_three_placements='not_qualified: matched prior and full eight-head same-pose depth checks outstanding; boundary-voxel result retained',
            RTF_release_windows=sum(r['rtf']>=.9 for r in records),
            H2_started=False,E2_implemented=False,F_started=False,
            promotion=dict(corrected_plus_G=False,all_free_plus_recovery=False,start_recovery=False)),
        frozen_geometry_comparison=load(directory/'frozen_geometry_comparison.json'),
        obligation_margin=load(directory/'obligation_margin_timeline.json'),
        diagnostic_metric_details=load(directory/'diagnostic_metrics.json'),
        new_qp_minimal_subsystems=load(directory/'new_qp_conflicts.json'),
        qp_family_ablations=load(directory/'qp_family_ablation.json'),
        qp_minimal_subsystems=[dict(tag=r['tag'],rows=len(r['conflicts']),families=sorted(set(c['family'] for c in r['conflicts'])),
            speed_excess_mps=[c['excess_over_speed_cap_mps'] for c in r['conflicts'] if 'excess_over_speed_cap_mps' in c]) for r in conflicts],
        near_plane_native=boxes,pipeline=load(directory/'pipeline_results.json'),
        incomplete=[
            'A: join veto ownership, goal tolerance and route-readiness evidence into a fully qualified single-cause ledger; all-subscriber/snapshot latency remain incomplete. The existing-summary obligation-margin timeline is delivered separately.',
            'B: resolve the 1229-versus-1227 diagnostic prior mismatch, then run the conditional XF1/XF2/frozen-B1 sequence. Earlier XF attempts with a completion-clock NameError are excluded.',
            'C: native hint parity is demonstrated before G. G-enabled near-guard/hint parity and end-to-end recording-toggle decision replay are still unqualified.',
            'D: RTF remains below 0.9. CPU and source-to-map delay measurements are diagnostic, not proof of the entire holding cause.',
            'E: offline family ablation also leaves all four problems infeasible after removing every CDF row; two become feasible when material-speed caps are removed. These ablations never authorize motion. Exact measured qdot, nonlinear d0 and complete historical row-margin provenance are absent. New failure matrix recording is available but was not enabled in the existing cohorts; Q7 is not fully met.',
            'G: complete matched-start 291-prior checks and full eight-head depth equivalence before any obstacle candidate-mainline window.',
            'H2: unstarted; no release or complete-round claim. The conditional H3 XF1 control completed; G and RTF gates are retained.',
            'F: the optional final three 16937 handoff trials are deferred, with no fabricated ToF evidence.',
        ],
        safety_contract=dict(h_m=.005,unified_margin='h+e+s unchanged',bootstrap_main_cells=291,map_ray_step_m=.025,
            ground_prior=False,body_swept_online=False,fixed_mount_voxels=22),
        runtime_notes=[
            'XF uses frozen planner binaries and current native map/fusion, actual frozen-camera optical receipt, cold-gate-compatible raw readiness, and repaired inherited completion-clock adapter.',
            'The extra Cdiag run is an empty-world diagnostic with G disabled. It is not an H2 release window.',
            'Near-plane fixtures and all interrupted launcher attempts are retained separately from the selected completed cohort rows.',
            'No map throughput semantics, pixel stride, frame rate, sensor range, hard floor, final GCDF/VBC checks, or freshness limits were relaxed.',
        ])
    xf1=[r for r in records if r['group']=='XF1' and r['cold_gate_records']>0]
    successes=sum(bool(r['arrival']) for r in xf1)
    report['conditional_XF1']=dict(completed_matched_windows=len(xf1),arrivals=successes,
        XF2_and_frozen_B1_triggered=len(xf1)==3 and successes<=1,
        note='Larger-prior frozen success is diagnostic and does not promote the 612 stack or change the main 291-cell prior.')
    if len(xf1)==3 and successes>=2:
        report['findings'].append('Matched XF1 restored frozen-planner arrival in '+str(successes)+'/3 windows with current evidence and 1227 prior cells. XF2 and frozen-B1 were not triggered by the registered sequence.')
        report['incomplete'][1]='B: XF1 completed; XF2 and frozen-B1 are not triggered after XF1 reaches at least two arrivals. The 612 M1 1229-versus-1227 mismatch remains unqualified.'
    save(directory/'round13_report.json',report)
    print(json.dumps(dict(status=report['status'],completed_diagnostic_windows=len(records),release_windows=report['gates']['RTF_release_windows'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('workspace',type=Path)
    args=parser.parse_args();summary(args.workspace,Path(__file__).resolve().parents[2])
