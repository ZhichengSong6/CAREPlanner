"""Round 36 paths and deterministic development-only experiment order."""
from pathlib import Path
import random
import sys
import time

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent / 'viscdf_round35'))
from common35 import FAMILIES, MONITOR, OUT as R35, R32, R34, ROOT, STUDY, WORKTREE, read, save, sha

OUT = STUDY / 'viscdf_round36'
TMP = ROOT / '.runtime_tmp/viscdf_round36'
V8 = R35 / 'PKG/v8/manifest.json'
SEED = 2026112620
ARMS = ('F0L', 'AV-R', 'AV-G', 'AV-O3')


def freeze(path, value):
    if path.is_file():
        if read(path) != value:
            raise RuntimeError(f'Frozen Round 36 record differs: {path}')
    else:
        save(path, value)


def order():
    rng = random.Random(SEED)
    rows = []
    variants = [
        (family, band, 1000 + family * 10 + band)
        for family in FAMILIES for band in range(1, 5)
    ]
    for repeat in (1, 2):
        for family, band, index in variants:
            arms = list(ARMS)
            rng.shuffle(arms)
            for arm in arms:
                rows.append(dict(slot=len(rows)+1, repeat=repeat, layout=index,
                                 family=family, variant=f'B{band}', arm=arm))
    return rows


def register():
    if (OUT / 'windows/starts.jsonl').exists():
        raise RuntimeError('Round 36 order must precede every formal trial')
    expected = '75ee7459fc0ad10d36c870cda6dbbdc794768a57c571b1f1e7b1adc720695871'
    if sha(V8) != expected or len(read(V8)['outputs']) != 94:
        raise RuntimeError('Frozen v8 manifest changed')
    seq = OUT / 'DR/ablations_order.json'
    freeze(seq, dict(seed=SEED, rows=order(), scope='dev-C development layouts only'))
    record = OUT / 'DR/order_registration.json'
    if not record.exists():
        save(record, dict(wall_ns=time.time_ns(), order_sha256=sha(seq), v8_sha256=expected,
                          eligible_only_after_arm_qualification=True))
    if read(record)['order_sha256'] != sha(seq):
        raise RuntimeError('Order registration does not bind the planned sequence')
    print('ORDER', len(order()), sha(seq), flush=True)


if __name__ == '__main__':
    register()
