"""After fresh assessment completes, perform only authorized reversible storage.

Waits without launching Gazebo; lossless original streams and verified duplicate
retirement only. No model parameter or protected task archive is changed.
"""
import json,subprocess,time
from round24_common import *

if __name__=='__main__':
    while True:
        p=OUT/'TB2/V3/assessment.json'
        if p.exists() and json.loads(p.read_text()).get('trial_count')==480:break
        time.sleep(1)
    # Let the assessment context release its exclusive host lease.
    time.sleep(1)
    subprocess.run(['/usr/bin/python3','experiments/viscdf_round24/compress_old_trial_streams.py','--apply'],cwd=WORKTREE,check=True)
    with allocation('Archive-backed redundant extraction cleanup'):
        packet=OUT/'retention_staging/c632f0002e1retry2';stream=packet/'causal_messages_redundant_v0.zlib';receipt=json.loads((packet/'extraction_redundant_v0.json').read_text())
        original=Path(receipt['original_archive']);identity=json.loads((R23/'CF/c632f0002e1retry2/bag_inputs.json').read_text())
        if not original.exists() or sha(original)!=identity['archive_sha256']:raise RuntimeError('Protected original round22 ZIP is not intact')
        if stream.exists():
            if sha(stream)!=receipt['stream_sha256']:raise RuntimeError('Unexpected redundant extraction')
            record=dict(path=str(stream),sha256=sha(stream),bytes=stream.stat().st_size,original_archive=str(original),original_archive_sha256=sha(original),original_archive_retained=True,unique_information_deleted=False)
            save(OUT/'disk/redundant_extraction_retirement.json',record);stream.unlink()
        print('Verified redundant extraction retired; original round22 ZIP intact',flush=True)
