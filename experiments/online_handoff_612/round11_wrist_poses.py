"""Preselect real calibration poses where the original clutter scene is visible to the wrist heads."""
import argparse
from pathlib import Path

import numpy as np
from oracle_ray_model import DepthOracle
from round11_host import save, sha
from round11_layer_probe import REL, ROOT, STUDY, default_runtime


def freeze(root):
    folder = root / REL / 'equivalence/wrist_supplement'
    output = folder / 'poses.json'
    if output.exists():
        return
    assets = default_runtime(root) / 'src/arm_description/urdf'
    source = root / STUDY / 'task_sweep_handoff/612_round7/g1/main/trials'
    world = root / STUDY / 'baseline/fixed/scenes/height_clutter.world'
    oracle = DepthOracle(assets / 'Arm.urdf', assets / 'Arm_with_self_filter_collision.urdf', world, 32)
    candidates = []
    for file in sorted(source.glob('*.npz')):
        with np.load(file) as archive:
            joint = archive['joint']
            for frame in sorted(set((0, len(joint)//2, len(joint)-1))):
                observation = joint[frame]
                candidates.append((file, frame, int(observation[0]), observation[1:8].tolist()))
    if not candidates:
        raise ValueError('Physical G1 source joint states were not found')
    q = np.asarray([c[3] for c in candidates])
    score = []
    for start in range(0, len(q), 64):
        bodies, heads = oracle.frames(q[start:start+64])
        for body, cameras in zip(bodies, heads):
            score.append([int(np.sum(oracle.rays(body, head)[1] >= 0)) for head in cameras[6:8]])
    score = np.asarray(score)
    chosen = []
    for merit in (score[:,0], score[:,1], np.min(score,axis=1)):
        index = max(range(len(q)), key=lambda i: (merit[i], int(np.sum(score[i])), -np.linalg.norm(q[i])))
        if merit[index] > 0 and index not in chosen:
            chosen.append(index)
    if not chosen:
        raise ValueError('No eligible archived wrist-visible poses')
    samples = []
    for index in chosen:
        file, frame, stamp, measured = candidates[index]
        samples.append(dict(tag='g1/main/trials/'+file.stem,source=str(file),source_sha256=sha(file),
              joint_row=frame,stamp_ns=stamp,q=measured,predicted_stride32_finite=score[index].tolist()))
    save(output, dict(poses=samples, models_sampled=len(candidates),files=len(list(source.glob('*.npz'))),
          world_sha256=sha(world),robot_sha256=sha(assets/'Arm.urdf'),rule='Largest predicted finite-pixel count for each wrist and their minimum among first/middle/last actual G1 measured samples. Prediction only selects poses; all A3 outcomes are independently measured.'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,default=ROOT)
    freeze(p.parse_args().workspace)
