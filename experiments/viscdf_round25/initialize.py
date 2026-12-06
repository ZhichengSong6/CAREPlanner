"""Pre-register the complete finite TB3 selection before any fit or CV result."""
from round25_common import *

def run():
    if (OUT/'protocol.json').exists():raise RuntimeError('Round25 already registered')
    protected=STUDY/'612_round21/online_stop.json'
    assert sha(protected)=='f584b71109a29554f3c0c8e2f444772a3acbebe9a8c4cea59914b162c2ec6b4d'
    protocol=dict(round=25,started_wall_ns=time.time_ns(),start_disk=json.loads((DISK/'live.json').read_text()),
                  authority='User complete round25 plan in this conversation: TB3 three-method selection, zero validation corrections, S1/e_S archived, F+M only.',
                  branch='research/viscdf-tb3-round25',parent_commit='80573909269c20813328bf2a18a1075bbe4a4844',
                  formal_start_limit=32,nonformal_start_limit=10,window_sim_s=60,seed=2026112620,
                  h_m=.005,signoff_VBC_m=.020,execution_VBC_m=.010,occupied_GCDF_hard_m=0.,prior_cells=1227,mask_cells=22,
                  latency_ns=21_000_000,maximum_state_age_ns=50_000_000,acceleration_rad_s2=[3,3,4,4,6,6,6],
                  controller_fingerprint=CONTROLLER,protected612_sha256=sha(protected),
                  no_component_release=True,V2_authorized=False,S1_and_eS_archived=True,
                  first_formal_max_bytes=75_000_000_000,startup_growth_bytes=4_000_000_000,reserve_bytes=10_000_000_000,
                  cap_bytes=100_000_000_000,pause_bytes=92_000_000_000)
    save(OUT/'protocol.json',protocol)
    rule=dict(registered_wall_ns=time.time_ns(),registered_before_fit=True,methods=['M-A','M-B','M-C'],
              development_order=['TB1_fit420','TB1_validation1_420','TB1_validation2_420','V3_480','boundary204','V4_480'],
              development_trials=2424,excluded_V4_wrong_optional_position_setting=37,
              folds=20,split_seeds=list(range(2026120625,2026120645)),split_unit='whole trial',train_count=1939,test_count=485,
              same_splits_all_methods=True,safety_factor=1.2,
              material_speed_upper_mps=[0,.005,.02,.05,.1,.2,.5,1,1.5,1.8,2.05,2.255,2.5,3,4,6,8,12,16],
              joint_speed_upper_rad_s=[0,.005,.02,.05,.1,.2,.5,1,1.5,1.8,2,2.255,2.5,3,4],
              zero_threshold=1e-9,
              source_speed='Same TB2 error-fitting origin: canonical decision command; production-boundary cohort uses its recorded pending velocity upper envelope. Older-state predictions use the same causal issued history. Deployment retains its more conservative measured/pending velocity envelope.',
              M_A='Exact existing supported-bin max times1.2 plus1nm and lower-bin prefix maximum. Empty bins stay unsupported.',
              M_B='Per-link nonnegative a+b*v+c*v^2. LP minimizes a*V+b*V^2/2+c*V^3/3; all training maximum material errors times1.2 are constraints; V is maximum observed source speed. Units mm for LP. HiGHS feasibility tolerance1e-9. Final outward rounding of a only corrects numerical residual, before any holdout evaluation.',
              M_C='Per-joint max absolute position error over every retained brake1ms sample and recorded state age, binned by absolute origin joint speed; times1.2 plus1e-9rad and lower-bin prefix maximum. Link bound is sum of upstream configuration-independent material lever bounds times joint error. Downstream joints do not contribute.',
              unsupported='Fail closed and count the trial uncovered in CV; report unsupported separately from finite maximum excess.',
              CV_coverage='For each held-out trial all seven maximum corresponding-material errors over all1ms brake samples and recorded ages must be <= the fitted link envelope.',
              selection='Only methods with zero uncovered trials in every one of20folds are eligible. Fit every method on all2424 and compute18-window CF_M. Among eligible methods choose lowest combined duration-weighted CF_M; exact numerical ties use M-A then M-B then M-C.',
              no_eligible='No V5, skipP3; continue independent P1/P2 and report decision to user.',
              V5_seed=2026120645,boundary_seed=2026120646,validation_corrections_allowed=0,
              AV_R_seed=2026120647,VQ_random_seeds=list(range(2026120648,2026120653)),bootstrap_seed=2026120653,bootstrap_replicates=10000)
    save(OUT/'TB3/preregistration.json',rule)
    save(OUT/'progress.json',dict(P1='registered; diagnosis/data extraction next',P2='not started',P3='blocked untilTB3 qualification',P4='requires selected fit',formal=0,nonformal=0,active_jobs=[]))
    save(OUT/'ST/initial_inventory.json',dict(current=[dict(path=str(protected),sha256=sha(protected),classification='safety; untouched')],released=[]))
    save(OUT/'LC/current.json',dict(formal=0,nonformal=0,rows=[]))
    print('Round25 registered; methods and splits frozen:',sha(OUT/'TB3/preregistration.json'))

if __name__=='__main__':run()
