"""Use an explicitly retained closed deployment as the legacy metadata template.

The legacy preparer replaces its windows list immediately. This hook changes
only where it reads that otherwise historical metadata, before the unchanged
frozen actor overlay. It never substitutes a missing science input or digest.
"""
from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET
from round26_common import ROOT, OUT, sha, save

TEMPLATE = ROOT / '.runtime_tmp/c636rg019e1/protocol.json'

@contextmanager
def retained_protocol():
    import run_empty_scene_control as legacy
    target = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/protocol.json'
    if target.exists():
        yield
        return
    payload = json.loads(TEMPLATE.read_text())
    assert len(payload['windows']) == 1
    original = legacy.read
    original_prepare = legacy.prepare_control
    def read(path):
        return copy.deepcopy(payload) if path == target else original(path)
    save(OUT / 'revision_C/bootstrap_protocol_template.json', dict(
        original_path=str(target), original_bytes_recovered=False,
        template=str(TEMPLATE), template_sha256=sha(TEMPLATE),
        scope='Historical metadata template only; preparer replaces windows and frozen actor overlay is independently SHA checked',
        original_sha256='b498e4c9e7703c53e43b4f9c858e4e11008393fbbde055b1f4522ecbccd70a49'))
    legacy.read = read
    def prepare(version, tag):
        # The retired 611 binary/atlas hashes are not the production identity.
        # Verify the actual registered frozen build before creating any tree.
        record_path = Path(os.environ['CARE_ROUND11_NATIVE_BUILD'])
        record = original(record_path)
        for rel, digest in record['changed_sources'].items():
            assert sha(Path(record['source_tree']) / rel) == digest, rel
        for binary in record['binaries'].values():
            assert sha(Path(binary['file'])) == binary['sha256'], binary['file']
        method = read(legacy.STUDY / f'full48_sensing_arrival_{version}_method.json')
        window0 = next(w for w in method['windows'] if w['tag'].endswith('_matched'))
        assert (window0['configuration'], window0['case'], window0['seed']) == ('height_clutter', '014', 2026112620)
        folder = ROOT / '.runtime_tmp' / tag
        runtime = legacy.copy_deployment_tree(folder)
        fixed = runtime.parent
        registry = read(fixed / 'scenes.json')
        world = (fixed / 'scenes/baseline.world').resolve()
        parsed = ET.parse(world).getroot().find('world')
        assert not parsed.findall('model')
        assert sorted(x.text for x in parsed.findall('include/uri')) == ['model://ground_plane', 'model://sun']
        registry['configurations']['baseline'] = dict(registry['configurations'][window0['configuration']],
            name='baseline', title='No added obstacles', obstacles=[], world=str(world), world_sha256=sha(world))
        save(fixed / 'scenes.json', registry)
        window = dict(window0, configuration='baseline', tag=tag)
        protocol = read(target); protocol['windows'] = [window]
        save(folder / 'protocol.json', protocol)
        deployment = read(legacy.STUDY / 'deployment.json')
        base = legacy.STUDY / 'baseline/fixed/runtime'
        retired = original(OUT / 'revision_C/legacy_missing_dependencies.json')
        fingerprints = {}; omitted = []
        for entry in method['sources']:
            path = ROOT / entry['path']
            if base not in path.parents:
                continue
            rel = path.relative_to(base)
            if rel.parts[0] not in ('src', 'scripts', 'devel') and rel.parent != Path('outputs/cdf_model_ab'):
                continue
            if str(path) in retired['retired_paths'] and entry['sha256'] in retired['wanted'] and not (runtime / rel).exists():
                omitted.append(entry)
                continue
            assert sha(runtime / rel) == entry['sha256'], rel
            fingerprints[str(rel)] = entry['sha256']
        deployment.update(output=str(folder), runtime=str(runtime), benchmark_protocol_sha256=sha(folder / 'protocol.json'))
        save(folder / 'deployment.json', deployment)
        save(folder / 'control_manifest.json', dict(original=window0, control=window, world_sha256=sha(world),
            native_and_online_sources=fingerprints, role='Legacy metadata staging followed by independently frozen current production overlay',
            current_build_sha256=sha(record_path), retired_611_preoverlay_artifacts=omitted))
        return folder, window
    legacy.prepare_control = prepare
    try:
        yield
    finally:
        legacy.read = original
        legacy.prepare_control = original_prepare
