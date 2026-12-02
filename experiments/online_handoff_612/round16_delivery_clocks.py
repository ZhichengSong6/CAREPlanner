"""Label retained liveness measurements by their actual clock; no robot input."""
import argparse
import json
from pathlib import Path


def annotate(stage):
    target = stage / 'delivery.json'
    report = json.loads(target.read_bytes())
    metrics = {p.parent.name: p for p in stage.glob('*/metrics/*/metrics.json')}
    for row in report['windows']:
        live = json.loads(metrics[row['tag']].read_bytes())['L1_L2']
        row['L1_legacy_wall_s'] = row.pop('L1', row.get('L1_legacy_wall_s'))
        row['L1_native'] = live['L1_native']
        row['L1_duration_sim_s'] = None
        row['L1_scope'] = ('Legacy offline duration uses wall time. Native silent ticks '
                           'are diagnostics, not an integrated simulation duration; '
                           'zero native samples means unavailable, not a pass.')
    report['clock_scope'] = {'near_s': 'simulation', 'L2': 'within two simulation seconds',
                             'L1_legacy_wall_s': 'wall', 'L1_duration_sim_s': 'not reconstructed'}
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    annotate(parser.parse_args().stage)
