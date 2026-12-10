"""Read the exact historical execution-map receipts around dev17's crossing."""
import gzip
import io
import json
import zipfile

import numpy as np

from common32 import OUT, R31, save, sha


def run():
    from map_codec29 import decode
    from snapshot_decoder import native_state

    tag = 'c641pf1g17029e1'
    directory = R31 / 'decision_audit' / tag
    receipt_file = directory / 'published_decision_payloads.json.gz'
    index_file = directory / 'consumed_float_maps.index.json'
    snapshots = directory / 'consumed_float_maps.sblocks'
    core = R31 / 'paper_windows/round31' / (tag + '.zip')
    chronology = json.loads((OUT / 'P3/dev17_chronology_extended.json').read_text())
    owner_file = OUT / 'P3/dev17_full_owner_commands.json'
    owner = json.loads(owner_file.read_text())
    assert sha(core) == chronology['core_sha256'] == owner['core_sha256']
    source = json.loads(gzip.decompress(receipt_file.read_bytes()))
    rows = [
        row for row in source['map_receipt_join']['rows']
        if row['receipt']['pid'] == 1483821 and row['receipt']['sequence'] in (21, 22, 23, 24)
    ]
    assert len(rows) == 4
    cell = chronology['minimum_cell']
    index = json.loads(index_file.read_text())['rows']
    found = {}
    wanted = {row['snapshot_sha256'] for row in rows} & {frame['sha256'] for frame in index}
    for raw, frame in decode(snapshots, index):
        digest = frame['sha256']
        if digest not in wanted:
            continue
        import hashlib
        assert hashlib.sha256(raw).hexdigest() == digest
        found[digest] = raw
        if wanted <= found.keys():
            break
    assert wanted == found.keys()
    with zipfile.ZipFile(core) as packet:
        with np.load(io.BytesIO(packet.read('window/physical_distances.npz'))) as distance:
            times = distance['t_ns']
            query_ns = [row['use_sim_ns'] for row in rows]
            steps = []
            for ns in sorted(set(query_ns + [14354000000, 14379000000, 14417000000, 14429000000])):
                i = int(np.searchsorted(times, ns))
                assert int(times[i]) == ns and int(distance['cell'][i]) == cell
                steps.append(dict(sim_ns=ns, nearest_cell=cell, link=int(distance['link'][i]),
                                  measured_distance_mm=1000 * float(distance['distance_signed_m'][i])))
    checks=[]
    for row in rows:
        raw=found.get(row['snapshot_sha256'])
        observed = None if raw is None else int(native_state(raw, row['use_sim_ns']).reshape(-1)[cell])
        checks.append(dict(row, cell=cell, cell_state=observed,
                           exact_payload_retained=raw is not None))
    result = dict(tag=tag, physical_samples=steps, execution_query_receipts=checks,
                  sources=[dict(file=str(p),sha256=sha(p)) for p in (core,receipt_file,index_file,snapshots,owner_file)],
                  cause_established='First crossing occurred during the committed planned deceleration tail. A predicted violation was published 26 ms later, and the tracker began external STOPPING 38 ms after the crossing.',
                  limitation='The exact payload for the earlier safe query is absent from the retained index. No newer map was substituted. The first unsafe query sees the same cell as UNKNOWN. Chronology does not separate nominal trajectory sampling, tracking and prior map classifications as sole causes.')
    save(OUT/'P3/dev17_exact_map_timing.json',result)
    return result


if __name__ == '__main__':
    print('DEV17_EXACT_MAP_TIMING', len(run()['execution_query_receipts']), flush=True)
