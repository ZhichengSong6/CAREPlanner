"""Offline positive-chord maps, native endpoint precedence and per-cell source witnesses."""

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from h4_rays import adapt
from h4_scene import replay
from i5_ray_chords import THRESHOLDS_MM, qualifies
from oracle_ray_model import digest


RULES = ("native25", "L0", "L5", "L10", "L25")


@lru_cache(1)
def kernel():
    path = Path(__file__).with_name("i5_free_grid.cpp")
    f = Path(tempfile.gettempdir()) / (
        "care_i5_cells_"
        + str(os.getuid())
        + "_"
        + digest(path.read_bytes())[:20]
        + ".so"
    )
    if not f.exists():
        fd, temp = tempfile.mkstemp(suffix=".so", dir=f.parent)
        os.close(fd)
        try:
            subprocess.run(
                ["c++", "-O3", "-std=c++14", "-fPIC", "-shared", str(path), "-o", temp],
                check=True,
            )
            os.replace(temp, f)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    fun = ctypes.CDLL(str(f)).i5_ray_cells
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    u = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    fun.argtypes = [
        d,
        d,
        u,
        ctypes.c_int,
        d,
        i,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        d,
        i,
        u,
    ]
    fun.restype = None
    return fun


def chord_map(a, b, hit):
    a = np.ascontiguousarray(a, dtype=np.float64).reshape(-1, 3)
    b = np.ascontiguousarray(b, dtype=np.float64).reshape(-1, 3)
    hit = np.ascontiguousarray(hit, dtype=np.uint8)
    if a.shape != b.shape or hit.shape != (len(a),):
        raise ValueError("Mismatched physical ray data")
    longest = np.zeros(replay.N)
    winner = np.full(replay.N, -1, np.int32)
    occ = np.zeros(replay.N, np.uint8)
    kernel()(
        a,
        b,
        hit,
        len(a),
        replay.LO,
        np.array(replay.SHAPE, np.int32),
        replay.RES,
        0.025,
        0.05,
        1.5,
        longest,
        winner,
        occ,
    )
    return longest, winner, occ


def head_image(scene, body, head, sid, targets=()):
    op = scene.optics
    rays = op.rays(body, head)
    native, pixel, surface = op.map_rays(head, rays)
    rows, a, b, k = adapt(head, op.pixels, rays)
    chord, which, occ = chord_map(a, b, k)
    grids = np.vstack(
        [native]
        + [
            np.maximum(qualifies(chord, L).astype(np.uint8), occ * 2)
            for L in THRESHOLDS_MM
        ]
    )
    source = {}
    for flat in targets:
        j = int(which[flat])
        best = int(rows[j]) if j >= 0 else None
        raw = int(pixel[flat]) if native[flat] else None

        def detail(row, kind):
            if row is None:
                return None
            return dict(
                head=int(sid),
                pixel_uv=op.uv[row].tolist(),
                physical_hit=int(rays[2][row]),
                surface=op.names[int(rays[1][row])],
                state=int(kind),
            )

        source[flat] = dict(
            longest_mm=float(chord[flat] * 1000),
            native=detail(raw, native[flat]),
            chord_source=detail(best, 2 if occ[flat] else 1),
            adapted_start_m=a[j].tolist() if j >= 0 else None,
            adapted_end_m=b[j].tolist() if j >= 0 else None,
            counterfactual_states=grids[1:, flat].tolist(),
        )
    return grids, source


def pose_image(scene, q, targets=()):
    b, h = scene.optics.frames(np.atleast_2d(q))
    state = np.zeros((len(RULES), replay.N), np.uint8)
    details = []
    for sid, head in enumerate(h[0]):
        grid, row = head_image(scene, b[0], head, sid, targets)
        np.maximum(state, grid, out=state)
        details.append(row)
    return state, details
