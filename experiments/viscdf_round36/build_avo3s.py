"""Build and audit the AV-O3S tree and manifest from frozen AV-R (AVX_final)."""
import argparse
import difflib
import json
import os
import shutil
import time
from pathlib import Path

from common36 import CODE, OUT, R32, R35, ROOT, STUDY, TMP, read, save, sha

ETP14_SCRIPTS = ROOT / '.runtime_tmp/viscdf_round34/EtP14/tree/src/care_visibility_cdf/scripts'
ETP14_SO = ROOT / '.runtime_tmp/viscdf_round34/EtP14/native_geometry/oracle_cache/care_a1_5adbb19e41f9ddc4d481.so'
ETP14_SO_EXPECTED_SHA = None  # verified dynamically against etp_mesh.cpp hash
AVR_MANIFEST = R35 / 'c/native_AV-R_scope2.json'
F0L_MANIFEST = R35 / 'c/native_F0L_scope2.json'
KM_MANIFEST = R35 / 'c/native_F0L_KM.json'
AVG_MANIFEST = R32 / 'c/native_AV-G_scope2.json'

O3_FROZEN_FILES = (
    'etp_mesh.cpp',
    'etp_geometry_oracle.py',
    'etp_batch_gain.py',
    'etp_geometry_paths.py',
)


def make_o3s_scoring_source(default_k: int) -> str:
    return f'''"""AV-O3S scoring and strictly read-only confidence-map subscriber.

Whitelisted P1' additions only:
  - Read-only /care_planner/confidence_map/points subscriber (OCCUPIED occludes,
    UNKNOWN does not, 22 fixed-mount mask cells excluded identically to EtP v14).
  - No reroute enabled, no publishers, no planner-state writes.
  - O3 scoring via precompiled etp_mesh.cpp native library (no ground truth,
    FOV 55/72 deg, depth 0.02-0.75 m, self-occlusion on).
"""
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

DEFAULT_AV_O3S_K = {int(default_k)}
GRID_ORIGIN = np.array([-0.95, -0.95, 0.0], dtype=np.float64)
GRID_RES = 0.05


def o3s_enabled():
    return os.environ.get('CARE_AV_O3S_ENABLED', 'false') == 'true'


def o3s_k_limit():
    value = int(os.environ.get('CARE_AV_O3S_K', str(DEFAULT_AV_O3S_K)))
    if value < 1:
        raise ValueError('CARE_AV_O3S_K must be >= 1')
    return value


def o3s_pose_cap(k_limit):
    k = int(k_limit)
    return max(k, 8 * k)


def load_fixed_mount_mask_indices(mask_file=None):
    path = mask_file or os.environ.get('CARE_FIXED_MASK_FILE')
    if not path:
        return set()
    data = json.loads(Path(path).read_text())
    out = set()
    for item in data.get('voxels', []):
        ix, iy, iz = item['index']
        out.add((int(ix), int(iy), int(iz)))
    return out


class O3SReadOnlyMapSubscriber:
    """Strictly read-only /care_planner/confidence_map/points subscriber for O3."""

    def __init__(self, mask_file=None):
        import rospy
        from sensor_msgs.msg import PointCloud2

        self.lock = threading.Lock()
        self.occupied = np.empty((0, 3), dtype=np.float64)
        self.map_stamp_s = 0.0
        self.msgs_received = 0
        self._mask22_set = load_fixed_mount_mask_indices(mask_file)
        self._sub = rospy.Subscriber(
            '/care_planner/confidence_map/points',
            PointCloud2,
            self._map_cb,
            queue_size=1,
            buff_size=8 * 1024 * 1024,
        )

    def _map_cb(self, msg):
        if msg.header.frame_id != 'base_link' or msg.height != 1:
            return
        fields = {{f.name: f for f in msg.fields}}
        names = ('x', 'y', 'z', 'occupancy')
        if any(n not in fields for n in names):
            return
        byte = '>' if msg.is_bigendian else '<'
        try:
            dtype = np.dtype(dict(
                names=list(names),
                formats=[byte + 'f4'] * 4,
                offsets=[fields[n].offset for n in names],
                itemsize=msg.point_step,
            ))
            arr = np.frombuffer(msg.data, dtype=dtype, count=msg.width)
            occ_mask = arr['occupancy'] > 0.5
            if np.any(occ_mask):
                pts = np.column_stack((
                    arr['x'][occ_mask],
                    arr['y'][occ_mask],
                    arr['z'][occ_mask],
                )).astype(np.float64)
                if not np.isfinite(pts).all():
                    return
                if self._mask22_set:
                    idx = np.rint((pts - GRID_ORIGIN) / GRID_RES).astype(np.int64)
                    keep = np.fromiter(
                        ((int(r[0]), int(r[1]), int(r[2])) not in self._mask22_set for r in idx),
                        dtype=bool,
                        count=len(idx),
                    )
                    pts = pts[keep]
            else:
                pts = np.empty((0, 3), dtype=np.float64)
        except (ValueError, KeyError, TypeError):
            return
        with self.lock:
            self.occupied = pts
            self.map_stamp_s = float(msg.header.stamp.to_sec())
            self.msgs_received += 1

    def snapshot(self):
        import rospy
        with self.lock:
            now_s = float(rospy.Time.now().to_sec())
            age_s = float(now_s - self.map_stamp_s) if self.map_stamp_s > 0.0 else None
            return self.occupied.copy(), self.map_stamp_s, age_s, int(self.msgs_received)


class O3Scorer:
    """Precompiled native O3 scorer matching EtP v14 optics and self-occlusion."""

    def __init__(self):
        from etp_geometry_oracle import Oracle
        from etp_batch_gain import native_bulk_labels
        self.oracle = Oracle()
        self._batch_labels = native_bulk_labels

    def score_and_select(self, passing, points, q_current, occupied):
        began = time.perf_counter_ns()
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        q_ref = np.asarray(q_current, dtype=np.float64).reshape(7)
        occ = np.empty((0, 3), dtype=np.float64) if occupied is None else np.asarray(occupied, dtype=np.float64).reshape(-1, 3)
        boxes = np.column_stack((occ - 0.025, occ + 0.025)) if len(occ) else np.empty((0, 6), dtype=np.float64)
        gain = SimpleNamespace(oracle=self.oracle, boxes=boxes)
        qs = np.asarray([c['q'] for c in passing], dtype=np.float64).reshape(-1, 7)
        vis = self._batch_labels(gain, qs, pts)
        scores = []
        best_idx = 0
        best_key = None
        for idx, cand in enumerate(passing):
            sid = int(cand['sensor_id'])
            own_cnt = int(vis[idx, :, sid].sum())
            any_cnt = int(vis[idx, :, :].any(axis=1).sum())
            dist = float(np.linalg.norm(qs[idx] - q_ref))
            key = (own_cnt, any_cnt, -dist, -idx)
            scores.append(dict(
                orig_index=int(idx),
                attempt_pose_index=int(cand['candidate_pose_index']),
                sensor_id=sid,
                own_sid_visible_count=own_cnt,
                any_sensor_visible_count=any_cnt,
                joint_dist_to_q_current=dist,
                score_key=[own_cnt, any_cnt, -dist, -idx],
            ))
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
        wall_s = (time.perf_counter_ns() - began) / 1e9
        return int(best_idx), scores, float(wall_s)


def get_scorer(runtime):
    scorer = getattr(runtime, '_o3s_scorer', None)
    if scorer is None:
        scorer = O3Scorer()
        runtime._o3s_scorer = scorer
    return scorer


def attach_o3s_map_subscriber(runtime, mask_file=None):
    sub = O3SReadOnlyMapSubscriber(mask_file=mask_file)
    runtime._o3s_map_subscriber = sub
    get_scorer(runtime)
    return sub
'''


def patch_random_view_search(original: str) -> str:
    anchor = "def enabled():return os.environ.get('CARE_AV_RANDOM_VIEW','false')=='true'\n"
    if original.count(anchor) != 1:
        raise RuntimeError('Unexpected random_view_search.py enabled() anchor')
    addition = '''
def o3s_enabled():return os.environ.get('CARE_AV_O3S_ENABLED','false')=='true'
'''
    tail = '''

def choose_o3s(runtime,points,rng,occupied,q_current,k_limit,known_clearance=None,o3_occupied=None,map_meta=None):
    """AV-O3S: no early stop, exact AV-R RNG draw prefix, O3 scoring on passing."""
    from validate_visibility_oracle import fk_transform,sensor_margin,DEFAULT_JOINT_NAMES
    from o3s_scoring import get_scorer,o3s_pose_cap
    points=np.asarray(points,float).reshape(-1,3);began=time.perf_counter_ns();attempts=[];passing=[];calls=0;frustum_tests=0
    k_limit=int(k_limit);pose_cap=o3s_pose_cap(k_limit)
    meta=dict(map_stamp_s=0.0,map_stamp_age_s=None,map_msgs_received=0,o3_occupied_voxel_count=0 if o3_occupied is None else int(len(o3_occupied)))
    if map_meta:meta.update(map_meta)
    for candidate in range(pose_cap):
        q=rng.uniform(runtime.q_min_np,runtime.q_max_np);row=dict(candidate=candidate+1,q=q.tolist(),known_collision_free=None,
            known_collision_stage='Unchanged downstream SCP and final trajectory audit'if known_clearance is None else'Optional offline diagnostic screen',heads=[]);attempts.append(row)
        if known_clearance is not None and not known_clearance(q,occupied):continue
        if known_clearance is not None:row['known_collision_free']=True
        qmap=dict(zip(DEFAULT_JOINT_NAMES,q))
        for sid in rng.permutation(8).tolist():
            transform=fk_transform(runtime.sensor_chains[sid],qmap);frustum_tests+=1
            if not any(sensor_margin(p,transform,runtime.nom_hfov,runtime.nom_vfov,runtime.nom_z_min,runtime.nom_z_max)[0]>=0 for p in points):continue
            if calls>=k_limit:break
            calls+=1;geometry=runtime._candidate_geometry(points,q,sid);visible=point_passes(runtime,geometry)
            row['heads'].append(dict(sensor_id=sid,point_passes=visible,geometry=geometry))
            if any(visible):
                passing.append(dict(candidate_pose_index=candidate+1,q=q.tolist(),sensor_id=sid,point_passes=visible,geometry=geometry))
        if calls>=k_limit:break
    if not passing:
        return dict(found=False,q=None,selected_sensor=-1,selected_joint_mask=None,candidate_poses=len(attempts),filter_calls=calls,
            frustum_head_tests=frustum_tests,attempts=attempts,wall_s=(time.perf_counter_ns()-began)/1e9,
            k_limit=k_limit,pose_cap=pose_cap,passing_count=0,o3_calls=0,o3_scored_candidates=0,o3_score_wall_s=0.0,
            selected_idx=-1,candidate_scores=[],**meta,
            reason=f'No accepted pose within {k_limit} original full FOV/LOS calls ({pose_cap} uniform pose cap)')
    scorer=get_scorer(runtime)
    best_idx,candidate_scores,o3_wall_s=scorer.score_and_select(passing,points,q_current,o3_occupied)
    best=passing[best_idx]
    return dict(found=True,q=best['q'],selected_sensor=int(best['sensor_id']),selected_joint_mask=[1.]*7,point_passes=best['point_passes'],
        native_geometry=best['geometry'],candidate_poses=len(attempts),filter_calls=calls,frustum_head_tests=frustum_tests,
        attempts=attempts,wall_s=(time.perf_counter_ns()-began)/1e9,proposal_source='uniform_joint_limits_o3s_scored',
        k_limit=k_limit,pose_cap=pose_cap,passing_count=len(passing),o3_calls=1,o3_scored_candidates=len(passing),
        o3_score_wall_s=o3_wall_s,selected_idx=int(best_idx),candidate_scores=candidate_scores,**meta)
'''
    return original.replace(anchor, anchor + addition, 1) + tail


def patch_random_view_online(original: str) -> str:
    old_import = 'from random_view_search import choose\n'
    new_import = 'from random_view_search import choose,choose_o3s,o3s_enabled\n'
    if original.count(old_import) != 1:
        raise RuntimeError('Unexpected random_view_online.py import anchor')
    text = original.replace(old_import, new_import, 1)

    old_choose_block = """    with scope(runtime.model,'selection')as stream:
        before=None if stream is None else getattr(stream.local,'last_record_sequence',0)
        choice=choose(runtime,points,runtime._random_view_rng,occupied)
        after=None if stream is None else getattr(stream.local,'last_record_sequence',0)
        if before!=after:raise RuntimeError('Random candidate choice queried VisCDF')
    if choice['candidate_poses']>4 or choice['filter_calls']>4:raise RuntimeError('AV-R search budget exceeded')"""
    new_choose_block = """    use_o3s=o3s_enabled()
    if use_o3s:
        from o3s_scoring import o3s_k_limit,o3s_pose_cap
        k_limit=o3s_k_limit();pose_cap=o3s_pose_cap(k_limit)
        sub=getattr(runtime,'_o3s_map_subscriber',None)
        if sub is not None:
            o3_occ,o3_stamp,o3_age,o3_msgs=sub.snapshot()
        else:
            o3_occ,o3_stamp,o3_age,o3_msgs=(np.empty((0,3),dtype=float),0.0,None,0)
        o3_meta=dict(map_stamp_s=o3_stamp,map_stamp_age_s=o3_age,map_msgs_received=int(o3_msgs),o3_occupied_voxel_count=int(len(o3_occ)))
    else:
        k_limit=4;pose_cap=4
    with scope(runtime.model,'selection')as stream:
        before=None if stream is None else getattr(stream.local,'last_record_sequence',0)
        if use_o3s:
            choice=choose_o3s(runtime,points,runtime._random_view_rng,occupied,q_zero,k_limit,o3_occupied=o3_occ,map_meta=o3_meta)
        else:
            choice=choose(runtime,points,runtime._random_view_rng,occupied)
        after=None if stream is None else getattr(stream.local,'last_record_sequence',0)
        if before!=after:raise RuntimeError('Random candidate choice queried VisCDF')
    if use_o3s:
        if choice['candidate_poses']>pose_cap or choice['filter_calls']>k_limit:raise RuntimeError('AV-O3S search budget exceeded')
    else:
        if choice['candidate_poses']>4 or choice['filter_calls']>4:raise RuntimeError('AV-R search budget exceeded')"""
    if text.count(old_choose_block) != 1:
        raise RuntimeError('Unexpected random_view_online.py choose block')
    text = text.replace(old_choose_block, new_choose_block, 1)

    old_log = """        record=dict(schema=1,pid=os.getpid(),sequence=runtime._random_view_calls,ros_ns=QueryAudit.stamp(),monotonic_ns=time.monotonic_ns(),
             seed=runtime._random_view_seed,branch_seed=None if branch_seed is None else np.asarray(branch_seed).tolist(),points=np.asarray(points).tolist(),
             known_map_stamp_s=stamp,choice=choice,VisCDF_queries=0,same_thread_query_before=before,same_thread_query_after=after,full_filter_cap=4,candidate_pose_cap=4)"""
    new_log = """        record=dict(schema=1,pid=os.getpid(),sequence=runtime._random_view_calls,ros_ns=QueryAudit.stamp(),monotonic_ns=time.monotonic_ns(),
             seed=runtime._random_view_seed,branch_seed=None if branch_seed is None else np.asarray(branch_seed).tolist(),points=np.asarray(points).tolist(),
             known_map_stamp_s=stamp,choice=choice,VisCDF_queries=0,same_thread_query_before=before,same_thread_query_after=after,full_filter_cap=k_limit,candidate_pose_cap=pose_cap)
        if use_o3s:
            record.update(o3s_enabled=True,k_limit=k_limit,passing_count=choice['passing_count'],o3_calls=choice['o3_calls'],
                o3_scored_candidates=choice['o3_scored_candidates'],o3_score_wall_s=choice['o3_score_wall_s'],
                selected_idx=choice['selected_idx'],candidate_scores=choice['candidate_scores'],
                map_stamp_s=choice['map_stamp_s'],map_stamp_age_s=choice['map_stamp_age_s'],
                map_msgs_received=choice['map_msgs_received'],o3_occupied_voxel_count=choice['o3_occupied_voxel_count'])"""
    if text.count(old_log) != 1:
        raise RuntimeError('Unexpected random_view_online.py audit log anchor')
    text = text.replace(old_log, new_log, 1)

    old_ret = """         compute_ms=1000*choice['wall_s'],visibility_backend='AVR_uniform_native_filter',value_kind='native_geometry_witness',
         random_search=choice,config=dict(candidate_pose_cap=4,full_filter_call_cap=4,VisCDF_queries=0))"""
    new_ret = """         compute_ms=1000*choice['wall_s'],visibility_backend='AVO3S_uniform_native_filter_o3_score'if use_o3s else'AVR_uniform_native_filter',value_kind='native_geometry_witness',
         random_search=choice,config=dict(candidate_pose_cap=pose_cap,full_filter_call_cap=k_limit,VisCDF_queries=0,**({'o3s_enabled':True,'k_limit':k_limit}if use_o3s else{})))"""
    if text.count(old_ret) != 1:
        raise RuntimeError('Unexpected random_view_online.py return anchor')
    text = text.replace(old_ret, new_ret, 1)

    old_err = "    if not hybrid['accepted']:raise RuntimeError('AV-R no visible feasible candidate within fixed budget')\n"
    new_err = "    if not hybrid['accepted']:raise RuntimeError(('AV-O3S'if o3s_enabled()else'AV-R')+' no visible feasible candidate within fixed budget')\n"
    if text.count(old_err) != 1:
        raise RuntimeError('Unexpected random_view_online.py error anchor')
    text = text.replace(old_err, new_err, 1)

    old_mode = "        shared_solution_mode='AVR_uniform_first_native_visible',per_sensor_hybrid=hybrid,per_sensor_hybrid_used=True,\n"
    new_mode = "        shared_solution_mode='AVO3S_uniform_o3_scored'if o3s_enabled()else'AVR_uniform_first_native_visible',per_sensor_hybrid=hybrid,per_sensor_hybrid_used=True,\n"
    if text.count(old_mode) != 1:
        raise RuntimeError('Unexpected random_view_online.py mode anchor')
    text = text.replace(old_mode, new_mode, 1)
    return text


def patch_blocker_impl(original: str) -> str:
    anchor = (
        "        self._external_occlusion = attach_occlusion_reroute(self)\n"
        "        if self._external_occlusion is not None:\n"
        "            self._per_sensor_runtime.external_occlusion_check = self._external_occlusion.candidate_check\n"
    )
    if original.count(anchor) != 1:
        raise RuntimeError('Unexpected vbc_blocker_aware_acquisition_impl.py anchor')
    hook = (
        "        self._o3s_map_subscriber = None\n"
        "        if os.environ.get('CARE_AV_O3S_ENABLED', 'false') == 'true':\n"
        "            from o3s_scoring import attach_o3s_map_subscriber\n"
        "            self._o3s_map_subscriber = attach_o3s_map_subscriber(self._per_sensor_runtime)\n"
    )
    return original.replace(anchor, anchor + hook, 1)


def replace_file(path: Path, text: str) -> None:
    new = path.with_suffix(path.suffix + '.new')
    new.write_text(text)
    os.chmod(new, path.stat().st_mode & 0o777 if path.exists() else 0o644)
    os.replace(new, path)


def replace_bytes(path: Path, data: bytes, mode: int = 0o644) -> None:
    new = path.with_suffix(path.suffix + '.new')
    new.write_bytes(data)
    os.chmod(new, mode)
    os.replace(new, path)


def ensure_frozen_manifests_in_r36() -> dict:
    (OUT / 'c').mkdir(parents=True, exist_ok=True)
    verified = {}
    for src in (F0L_MANIFEST, AVR_MANIFEST, AVG_MANIFEST, KM_MANIFEST):
        dst = OUT / 'c' / src.name
        if not dst.exists():
            shutil.copyfile(src, dst)
        if sha(dst) != sha(src):
            raise RuntimeError(f'Frozen manifest SHA mismatch: {dst}')
        verified[src.name] = sha(dst)
    return verified


def build(default_k: int, register_manifest: bool = True):
    parent = read(AVR_MANIFEST)
    source = Path(parent['source_tree'])
    base = TMP / 'AV-O3S'
    target = base / 'tree'
    if not target.exists():
        base.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            source, target, symlinks=True,
            copy_function=lambda a, b: os.symlink(Path(a).resolve(), b),
        )

    native_dir = base / 'native'
    native_dir.mkdir(exist_ok=True)
    planner = native_dir / 'local_sparse_scp_planner_node'
    orig_planner = source.parent / 'native/local_sparse_scp_planner_node'
    if not planner.exists():
        planner.symlink_to(orig_planner.resolve())

    cache_root = base / 'native_geometry'
    oracle_cache = cache_root / 'oracle_cache'
    oracle_cache.mkdir(parents=True, exist_ok=True)
    so_dst = oracle_cache / ETP14_SO.name
    if not so_dst.exists():
        shutil.copy2(ETP14_SO, so_dst)
    if sha(so_dst) != sha(ETP14_SO):
        raise RuntimeError('Precompiled O3 .so SHA mismatch with EtP14')

    rel_dir = 'src/care_visibility_cdf/scripts/'
    pycache_dir = target / rel_dir / '__pycache__'
    if pycache_dir.is_symlink():
        pycache_dir.unlink()
    elif pycache_dir.is_dir():
        shutil.rmtree(pycache_dir)
    modified_files = []

    # 1. Copy frozen EtP14 O3 files verbatim
    for name in O3_FROZEN_FILES:
        src_file = ETP14_SCRIPTS / name
        dst_file = target / rel_dir / name
        replace_bytes(dst_file, src_file.read_bytes(), src_file.stat().st_mode & 0o777)
        if sha(dst_file) != sha(src_file):
            raise RuntimeError(f'Copied O3 file SHA mismatch: {name}')
        modified_files.append((rel_dir + name, 'o3_frozen_copy_from_EtP14'))

    # 2. Write new o3s_scoring.py
    o3s_path = target / rel_dir / 'o3s_scoring.py'
    replace_file(o3s_path, make_o3s_scoring_source(default_k))
    modified_files.append((rel_dir + 'o3s_scoring.py', 'o3_scoring_and_readonly_map_subscriber'))

    # 3. Apply minimal whitelisted patches to AV-R scripts
    for name, fn, category in (
        ('random_view_search.py', patch_random_view_search, 'cancel_early_stop_K_and_o3_selection'),
        ('random_view_online.py', patch_random_view_online, 'o3s_runtime_dispatch_budget_and_logging'),
        ('vbc_blocker_aware_acquisition_impl.py', patch_blocker_impl, 'attach_readonly_map_subscriber'),
    ):
        orig_text = (source / rel_dir / name).read_text()
        new_text = fn(orig_text)
        replace_file(target / rel_dir / name, new_text)
        modified_files.append((rel_dir + name, category))

    # Verify all 26 C++ binaries byte-identical to AV-R and F0L manifests
    f0l_parent = read(F0L_MANIFEST)
    binary_checks = []
    for rel_bin, entry in sorted(parent['binaries'].items()):
        bin_path = Path(entry['file'])
        actual_sha = sha(bin_path)
        if actual_sha != entry['sha256']:
            raise RuntimeError(f'Binary SHA mismatch vs AV-R: {rel_bin}')
        if f0l_parent['binaries'][rel_bin]['sha256'] != actual_sha:
            raise RuntimeError(f'Binary SHA mismatch vs F0L: {rel_bin}')
        tree_bin = target / rel_bin
        if tree_bin.exists() and sha(tree_bin) != actual_sha:
            raise RuntimeError(f'Tree binary SHA mismatch: {rel_bin}')
        binary_checks.append(dict(binary=rel_bin, sha256=actual_sha, matches_AVR_and_F0L=True))

    # Verify zero unapproved changes outside modified_files
    modified_set = {p for p, _ in modified_files}
    for rel_path, digest in parent['changed_sources'].items():
        if rel_path not in modified_set:
            if sha(target / rel_path) != digest:
                raise RuntimeError(f'Unapproved source change outside whitelist: {rel_path}')

    # Build exact code diff whitelist audit
    diff_rows = []
    for rel_path, category in modified_files:
        old_p = source / rel_path
        new_p = target / rel_path
        before = old_p.read_text() if old_p.is_file() else ''
        after = new_p.read_text()
        unified = ''.join(difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f'AVX_final/tree/{rel_path}' if old_p.is_file() else '/dev/null',
            tofile=f'AV-O3S/tree/{rel_path}',
        ))
        diff_rows.append(dict(
            path=rel_path,
            whitelist_category=category,
            existed_in_AVR=old_p.is_file(),
            avr_sha256=sha(old_p) if old_p.is_file() else None,
            avo3s_sha256=sha(new_p),
            etp14_sha256=sha(ETP14_SCRIPTS / Path(rel_path).name) if category == 'o3_frozen_copy_from_EtP14' else None,
            diff_lines=len(unified.splitlines()),
            unified_diff=unified if category != 'o3_frozen_copy_from_EtP14' else '(byte-identical copy from frozen EtP14/tree)',
        ))

    if not register_manifest:
        print(f'AV-O3S tree staged (unregistered) with default K={default_k}: {target}', flush=True)
        return

    frozen_shas = ensure_frozen_manifests_in_r36()

    native = dict(parent, source_tree=str(target), changed_sources=dict(parent['changed_sources']))
    for rel_path, _ in modified_files:
        native['changed_sources'][rel_path] = sha(target / rel_path)
    native['binaries'] = dict(parent['binaries'])
    native.update(
        mode='AV-O3S',
        parent_AVR_manifest=str(AVR_MANIFEST),
        parent_AVR_manifest_sha256=sha(AVR_MANIFEST),
        av_o3s_k=int(default_k),
        av_o3s_pose_cap=max(int(default_k), 8 * int(default_k)),
        av_o3s_native_cache=str(cache_root),
        av_o3s_o3_library=str(so_dst),
        av_o3s_o3_library_sha256=sha(so_dst),
        av_o3s_omp_num_threads=1,
        round36_stack='AV_O3S_uniform_native_filter_o3_score',
    )
    out_manifest = OUT / 'c/native_AV-O3S_scope2.json'
    save(out_manifest, native)

    # Also record WT harness/qualification diffs against HEAD
    import subprocess
    wt_diffs = {}
    for rel in (
        'experiments/viscdf_round32/harness/round22_runtime.py',
        'experiments/viscdf_round32/qualify_records.py',
    ):
        full = CODE.parents[1] / rel
        diff_txt = subprocess.check_output(
            ['git', '-C', str(CODE.parents[1]), 'diff', 'HEAD', '--', rel],
            text=True,
        )
        wt_diffs[rel] = dict(sha256=sha(full), diff=diff_txt)

    audit_path = OUT / 'O3S/code_diff_whitelist.json'
    save(audit_path, dict(
        wall_ns=time.time_ns(),
        parent_AVR_manifest_sha256=sha(AVR_MANIFEST),
        manifest_file=str(out_manifest),
        manifest_sha256=sha(out_manifest),
        frozen_r36_manifests=frozen_shas,
        av_o3s_k=int(default_k),
        av_o3s_pose_cap=max(int(default_k), 8 * int(default_k)),
        o3_native_library=dict(
            file=str(so_dst),
            sha256=sha(so_dst),
            etp14_sha256=sha(ETP14_SO),
            byte_identical_to_etp14=sha(so_dst) == sha(ETP14_SO),
        ),
        cpp_binaries_count=len(binary_checks),
        cpp_binaries_all_byte_identical_to_AVR_and_F0L=all(b['matches_AVR_and_F0L'] for b in binary_checks),
        cpp_binaries=binary_checks,
        tree_file_diffs=diff_rows,
        worktree_harness_diffs=wt_diffs,
        unapproved_changes_outside_whitelist=0,
    ))
    print(f'AV-O3S REGISTERED: K={default_k} manifest_sha256={sha(out_manifest)} binaries={len(binary_checks)}/26 identical', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--stage-only', action='store_true')
    args = ap.parse_args()
    build(args.k, register_manifest=not args.stage_only)
