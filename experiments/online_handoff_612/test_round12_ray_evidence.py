from pathlib import Path
import os
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField

from ray_evidence import array
from ray_prediction import cell_chords, predict
from valid_ray_node import convert
from round12_runtime import check_finite_routes


def cloud(endpoints, hits, sensors=None):
    names = ["x", "y", "z", "origin_x", "origin_y", "origin_z", "sensor_id", "hit"]
    dtypes = ["<f4"] * 6 + ["<i4", "u1"]
    types = [PointField.FLOAT32] * 6 + [PointField.INT32, PointField.UINT8]
    points = np.zeros(len(hits), dtype=list(zip(names, dtypes)))
    for axis, values in zip("xyz", np.asarray(endpoints).T):
        points[axis] = values
    points["hit"] = hits
    if sensors is not None:
        points["sensor_id"] = sensors
    fields = [PointField(name, points.dtype.fields[name][1], kind, 1)
              for name, kind in zip(names, types)]
    return PointCloud2(width=len(points), height=1, point_step=points.dtype.itemsize,
                       row_step=points.nbytes, data=points.tobytes(), fields=fields)


class RayEvidence(unittest.TestCase):
    def test_adapter_clips_only_free_rows_and_preserves_legacy_finite_bytes(self):
        packet = cloud([[0,0,.75], [.3,0,.75], [0,0,.50], [0,0,.19],
                        [0,0,.73], [0,0,float("nan")], [0,0,.75]],
                       [0,0,1,2,0,0,0], [0,0,0,0,0,0,8])
        axes = np.repeat([[0.,0.,1.]], packet.width, axis=0)
        legacy = convert(packet, axes)
        current = convert(packet, axes, no_return_free=True)
        self.assertEqual(legacy.point_step, packet.point_step)
        self.assertEqual(current.point_step, legacy.point_step + 1)
        a = array(current)
        self.assertEqual(a["evidence_kind"].tolist(), [2, 2, 0])
        self.assertEqual(a["hit"].tolist(), [0, 0, 1])
        self.assertTrue(np.allclose(a["origin_z"], .15))
        tip = np.column_stack((a["x"][:2], a["y"][:2], a["z"][:2]))
        self.assertTrue(np.allclose(np.linalg.norm(tip - [[0,0,.75],[.3,0,.75]], axis=1), .025))
        self.assertEqual(current.data[2*current.point_step:3*current.point_step-1], legacy.data)

    def test_self_return_remains_strict_free_and_short_clipped_segment_is_dropped(self):
        packet = cloud([[0,0,.5], [0,0,.15], [0,0,.20]], [2,0,1])
        converted = array(convert(packet, np.repeat([[0.,0.,1.]], 3, axis=0),
                                  no_return_free=True, far=.20))
        self.assertEqual(converted["evidence_kind"].tolist(), [1, 0])
        self.assertEqual(converted["hit"].tolist(), [0, 1])
        self.assertAlmostEqual(converted["z"][0], .475)

    def test_empty_cell_writes_only_when_corrected_simulation_rule_is_enabled(self):
        rig = SimpleNamespace(primitives=[], chains=[], sensors=[[]])
        points = np.array([[0,0,.6]])
        def indices(xyz):
            x, y, z = np.rint(np.asarray(xyz) / .05).astype(int).T
            return x*10000+y*100+z
        opts = dict(grid_indices=indices)
        self.assertIsNone(predict(rig, [0.]*7, points, [], no_return_free=False, **opts))
        shot = predict(rig, [0.]*7, points, [], no_return_free=True, **opts)
        self.assertEqual(shot["no_return_ids"], [12])
        self.assertEqual(shot["rays"][0]["background"], "no_return_expected")
        self.assertEqual(shot["finite_ids"], [])
        self.assertAlmostEqual(cell_chords(np.zeros(3), [0,0,1], points, .15, .725)[0], .05)

    def test_deployed_route_gate_rejects_no_return_before_arm(self):
        checkout = Path(__file__).resolve().parents[2]
        self.assertEqual(set(check_finite_routes(checkout)),
                         {"live_tof_route.py", "measured_task_route.py"})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scripts = root / "src/care_visibility_cdf/scripts"
            scripts.mkdir(parents=True)
            (scripts / "live_tof_route.py").write_text("valid = (rays['hit'] != 0) & foreground")
            (scripts / "measured_task_route.py").write_text("valid = (rays['hit'] != 0) | foreground")
            with self.assertRaisesRegex(ValueError, "measured_task_route.py"):
                check_finite_routes(root)

    def test_native_model_and_map_evidence_transitions(self):
        include = Path(__file__).resolve().parents[2] / "src/care_confidence_map/include"
        source = """
#include <cassert>
#include "care_confidence_map/gazebo_ray_intrinsics.hpp"
#include "care_confidence_map/ray_free_provenance.hpp"
using namespace care_confidence_map;
int main() {
  auto camera=GazeboRayIntrinsics::fromHorizontalFov(240,335,.9599310885968813);
  assert(camera.angularErrorSquared(8,16,.5*camera.x(8),.5*camera.y(16),.5)<1e-20);
  IntrinsicsCheck check;
  assert(!check.ready());
  assert(check.observe(.009) && check.ready());
  assert(!check.observe(.0101) && !check.ready());
  assert(!check.observe(.001) && check.failed());
  RayFreeProvenance cell;
  cell.free(cell.no_return, 1., 5.);
  assert(cell.only_no_return && cell.dependsOnNoReturn(1., 5.));
  cell.free(cell.no_return | cell.finite, 2., 5.);
  assert(!cell.only_no_return && !cell.dependsOnNoReturn(2., 5.));
  cell.free(cell.no_return, 4., 5.);
  assert(!cell.dependsOnNoReturn(4., 5.) && cell.dependsOnNoReturn(7., 5.));
  cell.occupied();
  assert(cell.last_finite < 0. && !cell.only_no_return);
}
"""
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder)/"check.cpp", Path(folder)/"check"
            cpp.write_text(source)
            subprocess.run(["c++", "-std=c++14", "-I"+str(include), str(cpp), "-o", str(binary)],
                           check=True)
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
