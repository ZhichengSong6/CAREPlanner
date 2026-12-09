"""Verified all-frame lossless packing for ended round25 recordings only."""
import sys,json
from runtime_common import *

def run(tag,root=OUT):
    folder=root/'windows'/tag
    if not (folder/'launch_return.json').exists():raise RuntimeError('Recording has not ended')
    import round20_lossless_snapshots as codec
    class Route:
        def __truediv__(self,key):
            if key!='snapshots':raise RuntimeError('Unexpected codec route')
            return root/'windows'
    codec.stage=lambda root:Route()
    codec.run(ROOT,tag)
    receipt=folder/'float_map.delta.json'
    report=json.loads(receipt.read_text())
    if not report['all_frames_retained'] or not all(r['every_full_payload_sha256_equal'] for r in report['files']):raise RuntimeError('Incomplete lossless verification')
    save(OUT/'disk/map_packing'/(tag+'.json'),dict(tag=tag,root=str(root),receipt=str(receipt),sha256=sha(receipt),all_original_floating_payloads_retained=True,bytes_released=report.get('bytes_released'),anomalous_data_preserved=True))

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    with allocation('verified completed map compression'):
        old='--round23' in sys.argv
        for tag in [v for v in sys.argv[1:]if v!='--round23']:run(tag,R23 if old else OUT)
