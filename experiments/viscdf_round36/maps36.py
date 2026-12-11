"""Causal map samples from the development-window receipt archive."""
import gzip
import json
import zipfile

from common36 import R32, R34, V8, read, sha
from layout35 import archived_packet


def historical_windows():
    for row in read(V8.parent/'layouts.json'):
        index = row['scene_idx']
        if index < 1000:
            yield index, R32, row['original_reference']['tag']
        elif index in (1061,1191,1192,1393):
            failure = next(ref for ref in row['historical_f0l'] if not ref['reached'])
            yield index, R34, failure['tag']


def snapshots(root, tag):
    from map_codec29 import decode
    from snapshot_decoder import native_state
    audit = root/'decision_audit'/tag
    with zipfile.ZipFile(archived_packet(root,tag)) as archive:
        arm = json.loads(archive.read('window/result.json'))['clock']['arm_clock_ns']
    with gzip.open(audit/'published_decision_payloads.json.gz', 'rt') as file:
        rows = json.load(file)['map_receipt_join']
    if not rows['passed']:
        raise RuntimeError('Historical input join was not qualified')
    available = rows['rows']
    index = audit/'consumed_float_maps.index.json'
    container = audit/'consumed_float_maps.sblocks'
    archive_rows = read(index)['rows']
    retained = {row['sha256'] for row in archive_rows}
    choices = {}
    for elapsed in (0,3,10):
        cutoff = arm+elapsed*1_000_000_000
        candidates = [r for r in available if r.get('publication_sim_ns') is not None and
                      r['snapshot_sha256'] in retained and
                      cutoff-1_000_000_000<=r['publication_sim_ns'] and
                      max(r['use_sim_ns'],r['publication_sim_ns'])<=cutoff]
        if candidates:
            choices[elapsed] = max(candidates,key=lambda r:(r['publication_sim_ns'],r['use_sim_ns']))
    target_hashes = {r['snapshot_sha256'] for r in choices.values()}
    maps = {}
    for raw, row in decode(container,archive_rows) if target_hashes else ():
        identity = row['sha256']
        if identity in target_hashes:
            maps[identity]=raw
            if len(maps)==len(target_hashes):
                break
    packet_sha = sha(index)
    for elapsed in (0,3,10):
        if elapsed not in choices:
            yield elapsed, None, dict(tag=tag,reason='No retained causally prior publication/use pair')
            continue
        rec=choices[elapsed]
        identity=rec['snapshot_sha256']
        pub=rec['publication_sim_ns']
        yield elapsed,native_state(maps[identity],pub),dict(tag=tag,sha256=identity,
                publication_ns=pub,wanted_ns=arm+elapsed*1_000_000_000,
                age_s=(arm+elapsed*1_000_000_000-pub)*1e-9,archive_index_sha256=packet_sha)
