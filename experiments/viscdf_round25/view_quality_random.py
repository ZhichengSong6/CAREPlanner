"""The user-approved AV-R policy on the identical frozen VQ states."""
import sys
import numpy as np
from round25_common import *
from view_quality import Policy,evaluate,FrozenMap,clean_diagnostics
from random_view_search import choose

def run():
    import torch
    from a1_oracle import Oracle
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    os.environ.update(CARE_VISCDF_AUDIT_LOG='false',CARE_AV_ANALYTIC_SCORE='false',CARE_VISCDF_ONLY_VIEW_SEARCH='false')
    oracle=Oracle();runtime=Policy('V',oracle.limits).runtime
    # A hard trap proves that random proposals cannot accidentally query V1.
    def forbidden(*a,**kw):raise RuntimeError('AV-R invoked VisCDF value/gradient')
    for name in('forward','forward_union','forward_sensors','forward_sensor'):setattr(runtime.model.full_model,name,forbidden)
    source=WORKTREE/'src/care_visibility_cdf/scripts/random_view_search.py';registration=OUT/'VQ/R_registration.json'
    value=dict(source_sha256=sha(source),evaluation_source_sha256=sha(WORKTREE/'experiments/viscdf_round25/view_quality.py'),
        states_sha256=sha(OUT/'VQ/states.json'),seeds=list(range(2026120648,2026120653)),
        state_substream='uint32 little-endian first4 SHA256(state_id|master_seed)',uniform_joint_limits=True,
        candidate_pose_cap=4,original_full_filter_call_cap=4,original_frustum_precheck_all_heads=True,
        acceptance='First random pose with a native per-point FOV/LOS witness from any examined sensor; points/target set is unchanged.',
        known_collision='Unchanged downstream SCP/final trajectory audit, exactly the same placement as F0; no random-only preselection screen.',
        user_approval='User explicitly approved uniform joint-limit random poses with original filter and four-candidate budget',
        shared_online_offline_implementation=True,neural_query_trap=True)
    if registration.exists():
        if json.loads(registration.read_text())!=value:raise RuntimeError('Random policy registration changed')
    else:save(registration,value)
    for row in json.loads((OUT/'VQ/states.json').read_text())['rows']:
        if not row['restorable']:continue
        frozen=FrozenMap(row);runtime.external_occlusion_check=lambda p,q,s:frozen.external(runtime,p,q,s)
        for master in value['seeds']:
            target=OUT/'VQ/proposals'/row['id']/('R_%d.json'%master)
            if target.exists():continue
            seed=int.from_bytes(hashlib.sha256((row['id']+'|'+str(master)).encode()).digest()[:4],'little')
            proposal=choose(runtime,row['points'],np.random.RandomState(seed),frozen.occupied);metrics=evaluate(oracle,row,proposal,frozen)
            missing=[];proposal=clean_diagnostics(proposal,missing=missing)
            save(target,dict(state_id=row['id'],tag=row['tag'],stack=row['stack'],policy='R',master_seed=master,state_seed=seed,
                proposal=proposal,metrics=metrics,registration_sha256=sha(registration),VisCDF_queries=0))
        print('VQ random five seeds complete',row['id'],flush=True)

if __name__=='__main__':
    with allocation('Round25 VQ approved random proposals and exact O3 scoring'):run()
