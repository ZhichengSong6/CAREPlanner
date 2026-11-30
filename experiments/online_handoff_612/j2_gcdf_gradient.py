"""Frozen learned occupied-distance gradients for offline roadmap smoothing."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


class FrozenGradient:
    def __init__(self, scene, state):
        from h4_scene import replay
        from oracle_exploration import STUDY
        import numpy as np

        tag = scene.map_info["source_windows"][0]["tag"]
        rt = scene.root / ".runtime_tmp" / tag / "baseline/fixed/runtime"
        self.receipt = json.loads(
            next(
                rt.glob("outputs/c5_5_vbc_gcdf_regime/*/cdf_model_attestation.json")
            ).read_bytes()
        )
        gate = json.loads((scene.root / STUDY / "612_round9/i2/gate.json").read_bytes())
        if self.receipt["checkpoint_sha256"] != gate["checkpoint_sha256"]:
            raise ValueError("Checkpoint differs from the deployed I2 dependency")
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
        )
        env.pop("PYTHONPATH", None)
        self.process = subprocess.Popen(
            [
                str(Path.home() / "miniconda3/envs/viscdf/bin/python"),
                "-B",
                __file__,
                str(rt / "src/care_collision_cdf/scripts"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        try:
            self._send(
                dict(
                    receipt=self.receipt,
                    points=replay.COORDS[np.asarray(state) == 2].tolist(),
                )
            )
            self._receive()
        except BaseException:
            self.close()
            raise

    def _send(self, obj):
        self.process.stdin.write(json.dumps(obj) + "\n")
        self.process.stdin.flush()

    def _receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Offline learned-gradient process stopped")
        return json.loads(line)

    def __call__(self, q):
        self._send(q.tolist())
        gap, gradient, _ = self._receive()
        return gap - 0.010, gradient

    def minimum(self, poses):
        """Use the same all-occupied pairs and lattice as Executor.check_occupied."""
        self._send({"minimum": poses.tolist()})
        return self._receive()

    def failed_start_pairs(self, q, threshold):
        """Preserve all occupied-centre witnesses at a start shared by every route."""
        self._send({"start": q.tolist(), "threshold": float(threshold)})
        return self._receive()

    def close(self):
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("Offline learned-gradient process failed")


def worker(scripts):
    import contextlib
    import torch

    sys.path.insert(0, scripts)
    from collision_cdf_model import CollisionCDF

    spec = json.loads(sys.stdin.readline())
    r = spec["receipt"]
    if (
        hashlib.sha256(Path(r["checkpoint"]).read_bytes()).hexdigest()
        != r["checkpoint_sha256"]
    ):
        raise ValueError("Learned clearance weights have changed")
    with contextlib.redirect_stdout(sys.stderr):
        model = CollisionCDF(
            r["checkpoint"],
            device="cpu",
            checkpoint_key=r["checkpoint_key"],
            activation=r["activation"],
        )
    points = torch.tensor(spec["points"], dtype=torch.float32).reshape(-1, 3)
    print("true", flush=True)
    for line in sys.stdin:
        value = json.loads(line)
        if isinstance(value, dict) and "start" in value:
            pose = torch.tensor(value["start"], dtype=torch.float32).reshape(1, 7)
            failed = []
            with torch.no_grad():
                for i in range(0, len(points), 4096):
                    batch = points[i : i + 4096]
                    scores = model.model(
                        torch.cat((batch, pose.expand(len(batch), 7)), dim=-1)
                    ).reshape(-1)
                    failed.extend(
                        [i + int(k), float(scores[k])]
                        for k in torch.where(scores < value["threshold"])[0]
                    )
            print(json.dumps(failed), flush=True)
            continue
        if isinstance(value, dict):
            poses = torch.tensor(value["minimum"], dtype=torch.float32).reshape(-1, 7)
            record = {"learned_score": 1e6, "pose": None, "occupied_index": None}
            with torch.no_grad():
                for first in range(0, len(poses) * len(points), 4096):
                    ids = torch.arange(
                        first, min(first + 4096, len(poses) * len(points))
                    )
                    pairs = torch.cat(
                        (points[ids % len(points)], poses[ids // len(points)]), dim=-1
                    )
                    scores = model.model(pairs).reshape(-1)
                    idx = int(scores.argmin())
                    if float(scores[idx]) < record["learned_score"]:
                        k = first + idx
                        record = dict(
                            learned_score=float(scores[idx]),
                            pose=k // len(points),
                            occupied_index=k % len(points),
                        )
            print(json.dumps(record), flush=True)
            continue
        q = torch.tensor(value, dtype=torch.float32).reshape(1, 7)
        if len(points):
            d, g, k = model.scene_distance_and_gradient(points, q)
            result = (d.item(), g[0].tolist(), k.item())
        else:
            result = (1e6, [0.0] * 7, None)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    worker(sys.argv[1])
