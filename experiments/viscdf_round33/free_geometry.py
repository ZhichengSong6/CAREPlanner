"""Attribute archived FREE geometry on the original lattice without test access."""
import collections
import gzip
import hashlib
import json
import time
from xml.etree import ElementTree

import numpy as np

from common33 import OUT, R32, STUDY, read, save, sha
from cube_cell_depth32 import depth_in_cell
from cube_inputs32 import identities, load_mask22, source_world
from cube_measure32 import CENTERS, INDEX, intersections
from map_codec29 import decode
from physical_clearance import URDF
from snapshot_decoder import native_state

MASK = STUDY / '612_round11/b/phase_e_fixed_mount_voxels.json'


def mounted_base():
    """Exact deepest point in a closed cell intersecting a vertical cylinder."""
    base = ElementTree.parse(URDF).find("./link[@name='base_link']")
    rows = []
    for element in base.findall('collision'):
        origin = element.find('origin')
        x, y, z = map(float, origin.get('xyz').split())
        if any(map(float, origin.get('rpy').split())):
            raise ValueError('Expected axis-aligned mounting cylinders')
        shape = element.find('geometry/cylinder')
        radius, half = float(shape.get('radius')), float(shape.get('length'))/2
        for i in np.flatnonzero(np.all(np.abs(CENTERS-[x,y,z]) <= [.025+radius,.025+radius,.025+half], axis=1)):
            center = CENTERS[i]
            z_gap = max(0., abs(center[2]-z)-half)
            xy = np.abs(center[:2]-[x,y])
            floor, ceil = 0., .025-z_gap
            if ceil <= 0 or np.linalg.norm(np.maximum(xy-.025, 0.)) >= radius:
                continue
            for _ in range(40):
                mid = (floor+ceil)/2
                if np.linalg.norm(np.maximum(xy-.025+mid, 0.)) <= radius:
                    floor = mid
                else:
                    ceil = mid
            if floor > 1e-10:
                rows.append(dict(cell=int(i), name=element.get('name'), source='fixed_base', depth_m=floor))
    return rows


def geometry_rows(world):
    static = []
    for r in intersections(world):
        i = r['cell']
        depth, _ = depth_in_cell(CENTERS[i], r['lo'], r['hi'])
        if depth > 1e-10:
            kind = 'ground' if r['name'] == 'physical_ground' else 'scene_box'
            static.append(dict(cell=i, name=r['name'], source=kind, depth_m=depth))
    return static + mounted_base()


def catalog():
    old = read(R32/'CUBE/retained_snapshot_catalog.json')['rows']
    new = []
    for index in sorted((R32/'decision_audit').glob('*/consumed_float_maps.index.json')):
        tag = index.parent.name
        if not (R32/'windows'/tag/'world_observer.json').exists():
            continue
        new.append(dict(round=32, tag=tag, sources=[dict(
            index=str(index), index_sha256=sha(index),
            container=str(index.with_name('consumed_float_maps.sblocks')),
        )]))
    return old + new


def measure(entry, masked):
    tag = entry['tag']
    root = STUDY / ('viscdf_round' + str(entry['round']))
    world = source_world(root, tag)
    rows = geometry_rows(world)
    ids = np.array([r['cell'] for r in rows], dtype=int)
    times, pubs = identities(root, tag)
    physical_dir = OUT/'SAFE/physical_windows_libfcl'
    physical_path = physical_dir/(tag+'.json')
    physical = read(physical_path) if physical_path.exists() else None
    known_near = (physical or {}).get('sub5mm_box_times', {})
    seen = set()
    timed = []
    missing = []
    for source in entry['sources']:
        from pathlib import Path
        path = Path(source['index'])
        if sha(path) != source['index_sha256']:
            raise ValueError('Changed float map index')
        for raw, meta in decode(source['container'], read(path)['rows']):
            key = meta['sha256']
            if key in seen:
                continue
            if hashlib.sha256(raw).hexdigest() != key:
                raise ValueError('Float map payload hash mismatch')
            seen.add(key)
            if not times.get(key):
                missing.append(key)
                continue
            flags = np.ndarray((33212,), '<f4', buffer=raw, offset=57+16, strides=(135,))[ids] > .5
            sensor = np.ndarray((33212,), '<f8', buffer=raw, offset=57+32, strides=(135,))[ids].copy()
            optics = np.ndarray((33212,), '<f4', buffer=raw, offset=57+20, strides=(135,))[ids] > .5
            for ns, kind in sorted(times[key]):
                state = native_state(raw, ns)[ids]
                timed.append((ns, kind, state, flags, sensor, optics))
    if not timed:
        raise ValueError('No timed native snapshots')
    timed.sort(key=lambda r: (r[0], r[1]))
    stamp = np.asarray([r[0] for r in timed], np.int64)
    states = np.stack([r[2] for r in timed])
    prior = np.stack([r[3] for r in timed])
    sensory = np.stack([r[4] for r in timed])
    optics = np.stack([r[5] for r in timed])
    native_publications = np.asarray([r[1] == 'publication' for r in timed])
    nearest_hits = []
    for j, row in enumerate(rows):
        free = states[:,j] == 1
        if not free.any():
            continue
        indexes = np.nonzero(free)[0]
        last = indexes[-1]
        dt = np.diff(stamp)
        # Bounded observed-span estimate, never extends over an unavailable gap.
        adjacent = free[:-1] & free[1:] & (dt <= 100_000_000)
        visible = sensory[:,j]>=0
        pm = prior[:,j]
        row.update(masked=tuple(INDEX[row['cell']]) in masked, index=INDEX[row['cell']].tolist(),
                   free_count=int(free.sum()), first_free_ns=int(stamp[indexes[0]]),
                   last_free_ns=int(stamp[last]), adjacent_free_observed_span_s=float(dt[adjacent].sum()*1e-9),
                   first_following_state=int(states[last+1,j]) if last+1<len(stamp) else None,
                   bootstrap_flag_samples=int((free & pm).sum()),
                   sensor_only_samples=int((free & visible & ~pm & ~optics[:,j]).sum()),
                   optical_test_flag_samples=int((free & optics[:,j]).sum()),
                   has_publication_evidence=bool((free & native_publications).any()))
        close = np.asarray(known_near.get(row['name'], ()), np.int64)
        if len(close):
            possible = np.intersect1d(close, stamp[free])
            if len(possible):
                nearest_hits.append(dict(tag=tag, cell=row['index'], object=row['name'],
                                         coincident_ns=possible.tolist(), masked=row['masked']))
    actual = [row for row in rows if 'free_count' in row]
    return dict(round=entry['round'], tag=tag, payloads=len(seen), timed_states=len(timed),
                missing_stamps=len(missing), rows=actual,
                sub5_geometry_candidates_exact_stamp=nearest_hits,
                physical_replay_available=physical is not None,
                duration_scope='Time between adjacent retained FREE observations within 100 ms; observations do not prove continuity between versions.')


def run():
    mask = load_mask22(MASK)
    entries = catalog()
    entries.sort(key=lambda e: (e['tag'] not in ('c639eg39026e1','c639eg06023e1'), e['tag']))
    categories = collections.defaultdict(list)
    all_hits = []
    counts = collections.Counter()
    for e in entries:
        tag = e['tag']
        path = OUT/'SAFE/free_windows'/(tag+'.json.gz')
        if path.exists():
            result = json.loads(gzip.decompress(path.read_bytes()))
        else:
            result = measure(e, mask)
            path.parent.mkdir(parents=True, exist_ok=True)
            staged = path.with_suffix('.tmp')
            staged.write_bytes(gzip.compress(json.dumps(result, separators=(',',':')).encode(), mtime=0))
            staged.replace(path)
        counts['payloads'] += result['payloads']
        counts['times'] += result['timed_states']
        counts['missing_times'] += result['missing_stamps']
        counts['windows'] += 1
        for row in result['rows']:
            categories[row['source']].append((tag,row))
        all_hits.extend(result['sub5_geometry_candidates_exact_stamp'])
        print('FREE_GEOMETRY', tag, counts['windows'], len(entries), len(result['rows']), flush=True)
    by_source = {}
    for kind, group in categories.items():
        values = np.array([row['depth_m']*1000 for _,row in group])
        by_source[kind] = dict(window_object_cells=len(group), native_positions=len({row['cell'] for _,row in group}),
              affected_windows=len({tag for tag,_ in group}),
              depth_mm_percentiles=dict(zip(('p50','p95','p99','max'),map(float,np.percentile(values,[50,95,99,100])))),
              FREE_observations=sum(row['free_count'] for _,row in group),
              mask_rows=sum(row['masked'] for _,row in group),
              bootstrap_rows=sum(row['bootstrap_flag_samples']>0 for _,row in group),
              sensor_only_rows=sum(row['sensor_only_samples']>0 for _,row in group),
              observed_span_p50_p95_max_s=np.percentile([row['adjacent_free_observed_span_s'] for _,row in group],[50,95,100]).tolist(),
              later_occupied_rows=sum(row['first_following_state']==2 for _,row in group),
              later_unknown_rows=sum(row['first_following_state']==0 for _,row in group))
    save(OUT/'SAFE/free_attribution.json',dict(counts=counts, by_source=by_source,
        completed_ns=time.time_ns(), exact_sample_join_candidates=all_hits, mask_sha256=sha(MASK),
        limits=['Moving-link self-attribution absent; this pass covers static measured geometry.',
                'Contact or 5 mm proximity must use independently validated exact geometry and the relevant FREE version.',
                'The bootstrap flag alone does not disambiguate when a later sensor observation also contributed.']))
    print('FREE_GEOMETRY_COMPLETE', dict(counts), flush=True)


if __name__ == '__main__':
    run()
