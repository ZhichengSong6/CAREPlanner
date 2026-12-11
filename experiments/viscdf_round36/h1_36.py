"""Bind original KM final rejections to native candidate trajectories and route witnesses."""
from collections import Counter
import csv
import io
import json
import math
import re
import zipfile

import numpy as np

from common36 import OUT, R35, V8, read, save, sha
from routes36 import layouts

FAILED = {1061, 1191, 1192, 1393}
FIELD = re.compile(r'([A-Za-z0-9_]+)=([^ ,]+)')


def fields(archive, topic):
    name = f'native/{topic}.csv'
    return csv.DictReader(io.StringIO(archive.read(name).decode()))


def events(archive, topic):
    return [(int(row['%time']), dict(FIELD.findall(row['field.data'])))
            for row in fields(archive, topic)]


def numeric(value):
    result = float(value) if value is not None else None
    return result if result is not None and math.isfinite(result) else None


def raw_trajectories(archive):
    output = {}
    for row in fields(archive, 'raw_candidate_trajectory'):
        stamp = int(row['field.header.stamp'])
        points = []
        i = 0
        while row.get(f'field.points{i}.positions0'):
            points.append([float(row[f'field.points{i}.positions{j}']) for j in range(7)])
            i += 1
        if stamp in output or not points:
            raise RuntimeError(f'Nonunique native raw trajectory stamp {stamp}')
        output[stamp] = np.asarray(points)
    return output


def nearest(raw, route):
    edges = np.diff(route, axis=0)
    squared = np.sum(edges**2, axis=1)
    if np.any(squared == 0):
        raise RuntimeError('Repeated route segment')
    diff = raw[:, None, :] - route[None, :-1, :]
    projection = np.clip(np.sum(diff*edges, axis=2)/squared, 0, 1)
    distances = np.linalg.norm(diff-projection[:, :, None]*edges, axis=2)
    i, j = np.unravel_index(distances.argmin(), distances.shape)
    segment_lengths = np.sqrt(squared)
    position = (segment_lengths[:j].sum()+projection[i,j]*segment_lengths[j])/segment_lengths.sum()
    per_knot = distances.min(axis=1)
    return dict(minimum_rad=float(distances[i,j]), nearest_route_fraction=float(position),
                nearest_raw_knot=int(i), terminal_knot_rad=float(per_knot[-1]),
                max_of_knot_distances_rad=float(per_knot.max()))


def exposure(point, boxes):
    cell = np.rint((np.asarray(point)+[.95,.95,0])/.05).astype(int)
    if np.any(cell < 0) or np.any(cell >= [38,38,23]):
        return 'outside_grid'
    center = cell*.05+[-.95,-.95,0]
    if np.linalg.norm(center-point, np.inf)>1e-6:
        return 'not_cell_center'
    if cell[2]==0 or any(np.all(abs(center-box['center_m'])<=np.asarray(box['size_m'])/2+.025+1e-12)
                         for box in boxes):
        return 'OCCUPIED'
    return 'FREE'


def temporal_clusters(archive):
    output=[]
    for line in archive.read('native/candidate_vbc_summary.csv').decode().splitlines()[1:]:
        if 'has_violation=1' not in line or 'reason=selected_temporal_cluster' not in line or 'vbc_evidence=' not in line:
            continue
        timestamp,payload=line.split(',',1)
        evidence=json.JSONDecoder().raw_decode(payload.split('vbc_evidence=',1)[1])[0]
        output.append((int(timestamp),evidence))
    return output


def cluster_sources(clusters, stamp, target):
    attributed=[]
    for p in target:
        cell=np.rint(np.asarray(p)/.05).astype(int)
        hits=[(t,g,v) for t,g in clusters if t<=stamp for v in g['violations']
              if np.array_equal(np.rint(np.asarray(v['point'])/.05).astype(int),cell)]
        if not hits:
            attributed.append(None)
            continue
        t,g,v=hits[-1]
        attributed.append(dict(seconds_before_selection=(stamp-t)*1e-9,
                               native_candidate_stamp_ns=g['trajectory_stamp_ns'],bundle_sequence=g['bundle_seq'],
                               confidence=v['confidence'],current_visibility=v['current_visibility']))
    return attributed


def run():
    known = read(V8.parent/'known_map.json')
    scenes = {layout['index']:layout for layout in layouts()}
    records, selected = [], []
    for window in known['windows']:
        index = window['scene_idx']
        if index>=1000 and index not in FAILED:
            continue
        tag = window['tag']
        path = R35 / 'paper_windows/round35' / (tag+'.zip')
        digest = sha(path)
        route = np.asarray(read(OUT/'H2/routes'/f'{index}.json')['route']['route_q'])
        with zipfile.ZipFile(path) as archive:
            arm = json.loads(archive.read('window/result.json'))['clock']['arm_clock_ns']
            high = arm+10_000_000_000 if index<1000 else arm+60_000_000_000
            raw = raw_trajectories(archive)
            stamps = sorted(raw)
            local = [(stamp,row) for stamp,row in events(archive,'local_planner_summary')
                     if row.get('event')=='candidate_published']
            for stamp, evt in events(archive,'verification_outcome'):
                if not arm<=stamp<high or evt.get('result')!='unsafe' or evt.get('safety_gate')!='gcdf_occupied':
                    continue
                source = int(evt['raw_candidate_stamp_ns'])
                scope_end = min([stamp]+[x for x in stamps if x>source][:1])
                options = [(t,x) for t,x in local if source<=t<=scope_end]
                local_record = None
                if len(options)==1:
                    local_ns, local_fields=options[0]
                    local_record=dict(stamp_ns=local_ns, model_min=numeric(local_fields.get('min_d')),
                                      executable_primitive_min_m=numeric(local_fields.get('primitive_executable_min_distance_m')),
                                      normal_curve_violation=local_fields.get('normal_curve_violation'),
                                      normal_live_violation=local_fields.get('normal_live_violation'),
                                      join='unique candidate_published receipt between raw stamp and next candidate/final receipt')
                records.append(dict(layout=index,tag=tag,core_sha256=digest,
                                    sim_s=(stamp-arm)*1e-9,seq=int(evt['seq']),
                                    raw_stamp_ns=source,audited_stamp_ns=int(evt['audited_trajectory_stamp_ns']),
                                    final_occupied_m=numeric(evt.get('occupied_volume_min_m')), local=local_record,
                                    raw_duration_s=numeric(evt.get('raw_candidate_duration_s')),
                                    audited_duration_s=numeric(evt.get('constructed_executable_duration_s')),
                                    raw_to_route=nearest(raw[source],route) if source in raw else None,
                                    classification='other',
                                    classification_evidence='Final occupied rejection. The published local minimum describes its raw proposal and linearization. The exact locally checked positions for the final audited, retimed candidate are absent. The trace does not certify a model contradiction on identical inputs or lack of any feasible trust-region step.'))
            selected_rows=json.loads(archive.read('optics/D4.json'))['rows']
            waypoint=events(archive,'waypoint_summary')
            lifecycle=events(archive,'visibility_acquisition_summary')
            clusters=temporal_clusters(archive) if selected_rows else []
            for row in selected_rows:
                view=row['selected']
                stamp=view['ros_ns']
                nearby=[(t,x) for t,x in waypoint if t<=stamp and x.get('reason')]
                state=[(t,x) for t,x in lifecycle if t<=stamp and x.get('active_q_vis_token')==view['observation_token']]
                selected.append(dict(layout=index, tag=tag, sim_s=(stamp-arm)*1e-9,
                                     identity=view['selection_event'], observation_token=view['observation_token'],
                                     points=view['points'], known_labels=[exposure(point,scenes[index]['obstacles']) for point in view['points']],
                                     prior_candidate_vbc_cluster_witnesses=cluster_sources(clusters,stamp,view['points']),
                                     role='c47_visibility_acquisition' if nearby and nearby[-1][1]['reason']=='c47_visibility_acquisition' else None,
                                     same_token_prior_acquisition_receipts=len(state)))
    original=[row for row in records if row['layout']<1000]
    if len(original)!=344:
        raise RuntimeError('KM original native rejection denominator changed')
    result=dict(rows=records, original_rejections=344, failed_variant_rejections=len(records)-344,
                classes=dict(Counter(row['classification'] for row in records)),
                selection_rows=selected, no_test=True,
                km_selection_explanation='Known-map initialization preserves occupied labels but gives permanent test-known-free confidence only to free cells. With sensor forwarding zero, occupancy remains unchanged while occupied-cell confidence decays. Native ordinary candidate VBC admits low-confidence sweep cells to the temporal-cluster generator without checking the occupied label at this step. Selection rows retain matching native cluster confidence and visibility when available.',
                trajectory_distance_scope='Minimum over raw, timestamp-bound candidate knots to continuous piecewise-linear witness. Final executable may be different.')
    save(OUT/'H1/rejections.json',result)
    print('H1',len(records),'selections',len(selected),dict(Counter(p for v in selected for p in v['known_labels'])),flush=True)


if __name__=='__main__':
    run()
