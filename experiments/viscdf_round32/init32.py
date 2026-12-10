"""Freeze Round32 authority and parent identities before any deletion/window."""
import shutil
from common32 import *


def run():
    destination = OUT / 'protocol.json'
    if destination.exists():
        raise RuntimeError('Round32 already registered; never reset counters')
    for name in ('DK', 'DR', 'checks'):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    parent = R31 / 'PKG/v4/manifest.json'
    expected = '0d6959895190c7d369cc9f27b44b2d283bc9997fbcca3ce50d42ffb83d45cedb'
    assert sha(parent) == expected
    package = json.loads(parent.read_text())
    assert len(package['inputs']) == 5944 and len(package['outputs']) == 58
    closure = json.loads((R31 / 'P9/closure_complete.json').read_text())
    assert closure['paper_manifest_sha256'] == expected
    names = ['F0L_scope2', 'AV-R_scope2', 'AV-G_scope2', 'AV-RG_scope2',
             'EtP_v13', 'F1_pyfix_scope2', 'F1prime_scope2']
    records = []
    for name in names:
        source = R31 / 'c' / ('native_' + name + '.json')
        target = OUT / 'c' / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert sha(source) == sha(target)
        records.append(dict(file=str(source), sha256=sha(source)))
    disk = json.loads((STUDY / 'viscdf_round23/disk_v2/live.json').read_text())
    save(destination, dict(round=32, started_wall_ns=time.time_ns(),
         parent_commit='83c45bd0efa852c81bdc2b62da87d0497aba2ca9',
         branch='research/viscdf-paper-round32', formal_limit=185,
         nonformal_limit=30, infrastructure_releases_per_stage=3,
         tests_forbidden=True, V25=False, model='V1', brakes=False,
         h_m=.005, normal_signoff_m=.020, normal_execution_m=.010,
         escape_exception='Only independently certified monotone escape from d0 in[5,20)mm; all other cells10mm; h5mm unchanged',
         occupied_cube_online='Conditional on all preregistered P2 gates, never before',
         cube_gates=dict(delta_m_less_than=.018, voxel_rejection_reversal_at_least=.30,
                         geometry_max_error_m_at_most=.00001),
         prior_cells=1227, mask_cells=22, map_m=.05, ray_sample_m=.025,
         window_s=60, seed=2026112620, disk=disk,
         old_p0_stop_preserved=True, hardlink_dedup_forbidden=True,
         deletion_scope='User Round32 P0.1 six explicit categories; protection wins conflicts; no scope expansion',
         final_user_report='Inline chat sections0-10; never a link-only or markdown-file report'))
    save(OUT / 'DR/authority.json', dict(wall_ns=time.time_ns(),
         authority='User Round32 coding plan explicitly authorizes scoped deletion, new round counters, P0 revalidation and conditional component ladder',
         parent_manifest=str(parent), parent_manifest_sha256=expected,
         original58=[dict(name=r['name'],file=r['file'],sha256=r['sha256'])
                     for r in package['outputs']], frozen_manifests=records,
         parent_stop=str(R31/'P0/line_stop.json'),
         parent_stop_sha256=sha(R31/'P0/line_stop.json'),
         no_stop_archived_or_cleared=True, no_window_or_deletion_yet=True))
    print('ROUND32_REGISTERED', sha(destination), flush=True)


if __name__ == '__main__':
    run()
