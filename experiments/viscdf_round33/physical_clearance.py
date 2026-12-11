"""Recover real box and ground clearances from the original 1 ms streams."""
import ctypes
import json
import time
import zipfile

import numpy as np

from common33 import HERE, OUT, ROOT, STUDY, TMP, save, sha
from cube_inputs32 import source_world

PHYSICS = np.dtype([('ns', '<i8'), ('states', '<f8', 28), ('contacts', '<u4')])
STEP_NS = 1_000_000
URDF = ROOT / '.runtime_tmp/viscdf_round25/AVX_final/tree/src/arm_description/urdf/Arm_with_self_filter_collision.urdf'


class Geometry:
    def __init__(self):
        self.library = TMP / 'physical_geometry_libfcl33.so'
        self.lib = ctypes.CDLL(str(self.library))
        self.lib.clearance33_init.argtypes = [ctypes.c_char_p]
        self.lib.clearance33_error.restype = ctypes.c_char_p
        self.lib.clearance33_link.argtypes = [ctypes.c_int]
        self.lib.clearance33_link.restype = ctypes.c_char_p
        count = self.lib.clearance33_init(str(URDF).encode())
        if count != 24:
            raise RuntimeError((count, self.lib.clearance33_error().decode()))
        doubles = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        integers = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        self.lib.clearance33_batch.argtypes = [
            doubles, ctypes.c_int, doubles, ctypes.c_int,
            ctypes.c_double, doubles, integers,
        ]
        self.links = [self.lib.clearance33_link(i).decode() for i in range(count)]

    def distances(self, q, world):
        boxes = np.ascontiguousarray([[*b['center'], *b['size']] for b in world['boxes']],
                                      dtype=float).reshape(-1, 6)
        names = [b['name'] for b in world['boxes']]
        floor = world['ground_plane_z']
        if floor is not None:
            names.append('physical_ground')
        if not names:
            raise ValueError('No recorded environment geometry')
        values = np.empty((len(q), len(names)))
        witness = np.empty(values.shape, dtype=np.int32)
        if self.lib.clearance33_batch(q, len(q), boxes, len(boxes),
                float('nan') if floor is None else floor, values, witness):
            raise RuntimeError(self.lib.clearance33_error().decode())
        if not np.isfinite(values).all() or (witness < 0).any():
            raise RuntimeError('Incomplete geometry result')
        return names, values, witness


def window_physics(root, tag, path):
    with zipfile.ZipFile(path) as packet:
        clock = json.loads(packet.read('timing/task_clock.json'))
        arm = int(clock['arm_clock_ns'])
        physics = np.frombuffer(packet.read('window/physics.bin'), dtype=PHYSICS)
    times = np.repeat(physics['ns'], 2)
    times[::2] -= STEP_NS
    keep = (times >= arm) & (times <= arm+60_000_000_000)
    if not keep.any():
        raise ValueError('No armed physical samples')
    q = np.ascontiguousarray(physics['states'].reshape(-1,14)[keep, :7])
    times = times[keep]
    return times, q, arm, np.unique(times)


def measure(geometry, root, path):
    tag = path.stem
    times, q, arm, ticks = window_physics(root, tag, path)
    world = source_world(root, tag)
    names, values, witness = geometry.distances(q, world)
    rows = {}
    for col, name in enumerate(names):
        at = int(values[:, col].argmin())
        rows[name] = dict(minimum_mm=1000*float(values[at, col]), ns=int(times[at]),
                          link=geometry.links[witness[at, col]], q=q[at].tolist(),
                          samples_below_5mm=int((values[:, col] < .005).sum()))
    # Keep only data needed to cross-check a possible sub-threshold FREE interval.
    near = {}
    for col, name in enumerate(names):
        if name != 'physical_ground':
            near[name] = np.unique(times[values[:, col] < .005]).tolist()
    return dict(tag=tag, packet=str(path), world=world, rows=rows, sub5mm_box_times=near,
                samples=len(times), first_ns=int(ticks[0]), last_ns=int(ticks[-1]),
                missing_between_samples=int(np.maximum(np.diff(ticks)//STEP_NS-1, 0).sum()),
                arm_ns=arm, measured_last_elapsed_s=(int(ticks[-1])-arm)*1e-9)


def run():
    geometry = Geometry()
    # The known masked-excluded witness runs first as a validation case.
    paths = []
    for rn in (29, 30, 31, 32):
        root = STUDY / ('viscdf_round' + str(rn))
        paths.extend((rn, root, p) for p in (root / 'paper_windows').rglob('*.zip'))
    paths.sort(key=lambda item: ('c639eg06023e1' != item[2].stem, item[0], item[2].stem))
    rows, missing = [], []
    for rn, root, packet in paths:
        record = OUT / 'SAFE/physical_windows_libfcl' / (packet.stem + '.json')
        if record.exists():
            data = json.loads(record.read_text())
        else:
            try:
                data = measure(geometry, root, packet)
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as err:
                missing.append(dict(round=rn, tag=packet.stem, reason=str(err)))
                continue
            data['round'] = rn
            save(record, data)
        rows.append(data)
        finite = min((r['minimum_mm'] for r in data['rows'].values()), default=None)
        print('GEOMETRY', rn, packet.stem, len(rows), finite, flush=True)
    minima = sorted((dict(tag=w['tag'], round=w['round'], object=name, **r)
                     for w in rows for name, r in w['rows'].items()),
                    key=lambda r: r['minimum_mm'])
    worst_windows = []
    seen = set()
    for row in minima:
        if row['tag'] not in seen:
            worst_windows.append(row)
            seen.add(row['tag'])
    save(OUT / 'SAFE/physical_clearance_libfcl.json', dict(
        completed_ns=time.time_ns(), packets=len(paths), windows=len(rows), missing=missing,
        samples=sum(w['samples'] for w in rows), five_lowest_windows=worst_windows[:5],
        five_lowest_box_rows=[r for r in minima if r['object'] != 'physical_ground'][:5],
        sub5mm_box_windows=[r['tag'] for r in rows if any(r['sub5mm_box_times'].values())],
        link_names=geometry.links, library_sha256=sha(geometry.library),
        urdf_sha256=sha(URDF), source_sha256=sha(__file__),
        scope='Armed physical 1 ms pre/post records. Link1 through wrist3 collision primitives and original scene boxes or physical ground. Fixed base excluded. No collision/time interpolation or unrecorded-distance estimate.'))
    print('GEOMETRY_COMPLETE', len(rows), len(missing), flush=True)


if __name__ == '__main__':
    run()
