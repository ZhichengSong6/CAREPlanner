"""Recover the exact Round 35 development witness for each layout."""
import numpy as np

from common36 import FAMILIES, OUT, R35, freeze, read, sha
from enroll import read_variants, scene
from map_resolution import FrozenGeometry, scenario_paths
from reuse35 import adapted


def layouts():
    return [*(scene(i) for i in FAMILIES), *read_variants()]


def recover_all():
    module = adapted('map_resolution', [
        ('attempted_edges=len(visited),certified_edges=certified,route_nodes=len(route))',
         'attempted_edges=len(visited),certified_edges=certified,route_nodes=len(route),route_q=nodes[route].tolist())'),
    ])
    geometry = FrozenGeometry()
    for item in layouts():
        index = item['index']
        prior = R35 / 'LAYOUT/rows' / f'{index}.json'
        evidence = read(prior)
        target = OUT / 'H2/routes' / f'{index}.json'
        source, _ = scenario_paths(dict(index=item['source_scene'], split='development'))
        if sha(source) != evidence['witness_sha256']:
            raise RuntimeError('Witness source changed')
        with np.load(source) as archive:
            witness = np.ascontiguousarray(archive['q'], dtype=float)
        route = module.Roadmap(geometry, item['obstacles'], 1).run(witness, evidence['seed'])
        if route['best_lower_m'] != evidence['certificate_lower_m']:
            raise RuntimeError(f'Round 35 route lower bound changed in {index}')
        poses = np.asarray(route['route_q'])
        if not np.array_equal(poses[[0,-1]], witness[[0,-1]]):
            raise RuntimeError(f'Round 35 route endpoints changed in {index}')
        freeze(target, dict(index=index, source_scene=item['source_scene'], band=item.get('target'),
                            route=route, prior_evidence_sha256=sha(prior), witness_sha256=sha(source),
                            development_only=True))
        print('ROUTE', index, route['route_nodes'], route['best_lower_m'], flush=True)


if __name__ == '__main__':
    recover_all()
