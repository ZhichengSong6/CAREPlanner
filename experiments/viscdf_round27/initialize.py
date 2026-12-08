"""Freeze Round26 authority, statistical definitions and relative run order."""
import subprocess
import numpy as np
from round26_common import *

TASKS = [('002','baseline'),('015','nonblocking_box'),('025','baseline'),
         ('022','baseline'),('019','baseline'),('005','detour_box'),
         ('005','nonblocking_box'),('007','nonblocking_box'),('015','detour_box')]
MODES = ['F0L','AV-R','AV-G','AV-RG']

def repeat_order():
    # Separate stream: inserting the extra F0L must not change the prescribed
    # two permutations of four modes for any task.
    rng = np.random.RandomState(2026112620)
    positions = np.random.RandomState(2026112620)
    rows = []
    for case, scene in TASKS:
        sequence = []
        for repeat in (2,3):
            sequence += [dict(mode=MODES[int(i)],repeat=repeat) for i in rng.permutation(4)]
        slot = int(positions.randint(9))
        sequence.insert(slot,dict(mode='F0L',repeat=1))
        for item in sequence:
            rows.append(dict(index=len(rows),case=case,scene=scene,**item))
    if len(rows)!=81 or len({(r['mode'],r['case'],r['scene'],r['repeat']) for r in rows})!=81:
        raise RuntimeError('Invalid repeated-task identities')
    return dict(seed=2026112620,algorithm='NumPy RandomState MT19937',
        numpy_version=np.__version__,prescribed_permutations='For each fixed task: permutation4 for repeat2, then permutation4 for repeat3; one persistent RNG stream.',
        extra_F0L='No byte-exact decision-source proof: fresh F0L repeat1 is inserted in a slot0..8 from an independent same-seed stream; does not alter the prescribed permutations.',
        task_order=[list(t) for t in TASKS],modes=MODES,rows=rows,formal_repetition_windows=81,
        GEN_priority='Finish current window; once GEN40 is fixed/loaded and R-GEN passes, run its development10 before resuming the relative repeat order.',
        valid_result_retry_forbidden=True)

def run():
    OUT.mkdir(exist_ok=True); scratch_environment()
    protocol_path=OUT/'protocol.json'
    if not protocol_path.exists():
        save(protocol_path,dict(round=26,started_wall_ns=time.time_ns(),
            authority='User Round26 plan: first paper excludes brakes; stop TB-D2 and dependent CF/timing; frozen AV builds; GENdev10;81 repeat windows if F0L equality unproved;EtP rehearsal only;paper package.',
            branch='research/viscdf-paper-round26',parent_commit='89318e452e2dd390c811fc27ee8a7148f28e3b1c',
            start_disk=json.loads((DISK/'live.json').read_text()),formal_start_limit=92,
            nonformal_start_limit=10,window_sim_s=60,seed=2026112620,
            brake_layer_in_first_paper=False,TB_D2_resume_forbidden=True,TB_raw_deletion_authorized=False,
            V5=False,Fplus=False,V2=False,component_release=False,simulation_only=True,
            h_m=.005,signoff_VBC_m=.02,execution_VBC_m=.01,occupied_GCDF_hard_m=0.,
            prior_cells=1227,fixed_mask_cells=22,map_width_m=.05,ray_sample_m=.025,
            controller_fingerprint=CONTROLLER,first_formal_max_bytes=75_000_000_000,
            startup_growth_bytes=4_000_000_000,reserve_bytes=10_000_000_000,
            cap_bytes=100_000_000_000,pause_bytes=92_000_000_000,
            background_numerical_work_during_formal_window=False,
            protected612_sha256=sha(STUDY/'612_round21/online_stop.json')))
    immutable(OUT/'ORD/repeat_order.json',repeat_order())
    immutable(OUT/'STAT/preregistration.json',dict(
        primary='F0L versus AV-R',secondary=['F0L versus AV-G','F0L versus AV-RG'],
        repeats_per_task=3,tasks=9,windows_per_mode=27,
        arrival_CI='Two-sided95% Wilson; z=1.959963984540054',
        timing='Per-task median of3; not_reached=60s; ratios=ablation/F0L; geometric mean across9 fixed tasks.',
        timing_bootstrap='10000 draws; independently resample3 windows within each task and mode; fixed9 tasks, no outer task resampling.',
        bootstrap_seed=2026120726,bootstrap_replicates=10000,
        Wilcoxon='Two-sided exact conditional sign enumeration of nonzero paired per-task median time differences; midranks for ties; report effective n and zeros. Nine task pairs.',
        common_arrival='Same task and repeat identity; retain pairs where both arrive, ratio of arrival-time medians; report pair count.',
        sensor_seen='Pool successful target instances/observable target instances; bootstrap whole windows within mode,10000 draws; selected and any sensor separately; disclose censored instances.',
        waiting='Median cumulative waiting across27 windows per mode; whole-window percentile bootstrap95%CI,10000 draws.',
        speed_claim='Only ratio CI wholly above1 supports faster VisCDF; wholly below1 supports the opposite direction; an interval containing1 does not support that speed claim.'))
    immutable(OUT/'ETP/preregistration.json',dict(
        switch='CARE_ETP_BASELINE',default=False,candidates=32,retry_candidates=64,
        retry_only_if_all_zero_gain=True,distance_weight=.5,max_route_signoffs=4,
        exploration_timeout_sim_s=10.,candidate_distribution='Independent uniform within original seven joint limits',
        workspace=dict(x=[-.95,.95],y=[-.95,.95],z=[0.,1.15]),
        gain='Current UNKNOWN voxel centers visible to any of8 sensors under O3 ray oracle; union count, no duplicate sensor credit.',
        score='G*exp(-0.5*joint_L2_distance)',goal_first=True,
        guidance='Existing F0 geometric fallback; no new guidance algorithm',
        neural_selection_queries=0,neural_guidance_queries=0,
        seed=2026112620,no_task_tuning=True,formal_EtP_windows_authorized=False,
        rehearsal_case='010',rehearsal_limit=2))
    print('Round26 frozen:',sha(protocol_path),'repeat order:',sha(OUT/'ORD/repeat_order.json'),flush=True)

if __name__=='__main__': run()
