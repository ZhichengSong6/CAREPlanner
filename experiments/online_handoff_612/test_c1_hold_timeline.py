"""Check actual probe transport purity, historical source continuity and overlapping hold causes."""

import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from zipfile import ZipFile
from c1_hold_timeline import armed_bounds, process, resolve
from c1_install_probe import CPP, HDR, instrument, original

HERE = Path(__file__).resolve().parent
W = HERE.parents[1]
R = W.parents[1] if W.parent.name == ".worktrees" else W


class HoldTest(unittest.TestCase):
    def test_repair_latch_cannot_explain_normal_mode_or_an_active_solve(self):
        h = dict(
            running="0",
            requested="0",
            repair="0",
            repair_no_progress="1",
            frontier="1",
            reference_ready="1",
            joint_ready="1",
            native_block="none",
        )
        self.assertEqual(
            resolve(h, {}, None, [], None, None)[0], "ready_without_request"
        )
        h["repair"] = "1"
        self.assertEqual(
            resolve(h, {}, None, [], None, None)[:2],
            ("named_state", "repair_no_progress"),
        )
        h["running"] = "1"
        self.assertEqual(resolve(h, {}, None, [], None, None)[0], "solving")

    def test_exact_registered_interval_excludes_post_arm_overshoot(self):
        receipt = {
            "result": {"benchmark_window": {"start_ros_ns": 91, "end_ros_ns": 99}}
        }
        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp)
            tag = "seed2"
            self.assertEqual(armed_bounds(stage, tag, receipt)["end_ros_ns"], 99)
            p = stage / "timing" / tag / "task_clock.json"
            p.parent.mkdir(parents=True)
            p.write_text(
                json.dumps(
                    {
                        "clock_domain": "sim",
                        "target_sim_duration_s": 60.00000000000001,
                        "arm_clock_ns": 100,
                        "cutoff_ros_ns": 60_000_000_100,
                    }
                )
            )
            self.assertEqual(
                armed_bounds(stage, tag, receipt)["end_ros_ns"], 60_000_000_100
            )

    def test_real_frozen_source_roundtrip_is_exact(self):
        # Old versions have fewer diagnostics. Do not substitute a contemporary
        # planner in their place.
        paths = [R / "experiments/phase_e_static_baseline_20261030/overlay", R, W]
        paths.extend(
            p
            for p in (
                R / ".runtime_tmp" / tag / "baseline/fixed/runtime"
                for tag in ("c616f2clutter1", "c617g2clutter1")
            )
            if (p / CPP).is_file()
        )
        for path in paths:
            old = (path / CPP).read_text()
            changed, columns = instrument(old, (path / HDR).read_text())
            self.assertEqual(original(changed), old)
            self.assertIn("running", columns)
            self.assertNotIn(
                "requestPlanLocked",
                changed[
                    changed.index("// CARE_C1_READONLY_SAMPLE_BEGIN") : changed.index(
                        "// CARE_C1_READONLY_SAMPLE_END"
                    )
                ],
            )

    def test_native_recorder_on_off_preserves_every_decision(self):
        # The deployed RAII implementation is built here, with ROS output isolated.
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "ros").mkdir()
            (p / "std_msgs").mkdir()
            (p / "ros/ros.h").write_text(
                '#pragma once\n#include <iostream>\nnamespace ros { struct Publisher { template<class M> void publish(const M& m) const { std::cerr<<m.data<<"\\n"; } }; struct NodeHandle {template<class M> Publisher advertise(const char*,int,bool){return {};} }; }'
            )
            (p / "std_msgs/String.h").write_text(
                "#pragma once\n#include <string>\nnamespace std_msgs { struct String {std::string data;}; }"
            )
            (p / "main.cpp").write_text(
                '#include "c1_hold_probe.hpp"\n#include <iostream>\nint main(){ros::NodeHandle node; int sequence=0; for(int i=0;i<150;++i){care_hold_accounting::Snapshot s(node);const bool busy=i%3==0; const bool safe=i%5!=0; if(s.enabled())s.stream()<<"tick="<<i<<" busy="<<busy; if(!busy&&safe)++sequence;std::cout<<i<<" "<<busy<<" "<<safe<<" "<<sequence<<"\\n";}}\n'
            )
            subprocess.run(
                [
                    "c++",
                    "-std=c++14",
                    "-I",
                    str(p),
                    "-I",
                    str(HERE),
                    str(p / "main.cpp"),
                    "-o",
                    str(p / "test"),
                ],
                check=True,
            )

            def run(on):
                return subprocess.run(
                    [str(p / "test")],
                    env=dict(os.environ, CARE_HOLD_TIMELINE=on),
                    check=True,
                    capture_output=True,
                )

            disabled = run("false")
            enabled = run("true")
            self.assertEqual(disabled.stdout, enabled.stdout)
            self.assertEqual(len(enabled.stdout.splitlines()), 150)
            self.assertEqual(len(enabled.stderr.splitlines()), 150)
            self.assertFalse(disabled.stderr)

    def test_every_10ms_bin_has_one_owner_missing_stays_unknown(self):
        n = 1_000_000_000
        buf = io.BytesIO()
        with ZipFile(buf, "w") as z:
            names = ["field.name%d" % i for i in range(7)]
            vel = ["field.velocity%d" % i for i in range(7)]
            head = "%time,field.header.stamp," + ",".join(names + vel) + "\n"
            rows = [
                str(t)
                + ","
                + str(t)
                + ","
                + ",".join(["J%d" % i for i in range(7)] + ["0.0"] * 7)
                + "\n"
                for t in range(n - 10_000_000, n + 150_000_000, 10_000_000)
            ]
            z.writestr("run/joint_states.csv", head + "".join(rows))
            z.writestr(
                "run/tracker_summary.csv",
                "%time,field.data\n"
                + "".join(
                    str(t)
                    + ",sample_ros_ns="
                    + str(t)
                    + " source=last_reference_hold execution_state=HOLD\n"
                    for t in range(n, n + 150_000_000, 10_000_000)
                ),
            )
            z.writestr(
                "run/candidate_admission_status.csv",
                "%time,field.data\n"
                + str(n + 10_000_000)
                + ",session=s sequence=1 raw_candidate_stamp_ns=100 admission_stage=gcdf\n"
                + str(n + 40_000_000)
                + ",session=s sequence=1 raw_candidate_stamp_ns=100 admission_stage=terminal\n",
            )
        with ZipFile(buf) as z:
            p = dict(
                ros_ns=str(n),
                running="0",
                requested="0",
                joint_ready="1",
                reference_ready="1",
            )
            result, ticks = process(
                z, dict(start_ros_ns=n, end_ros_ns=n + 100_000_000), [(n, p)], "fixture"
            )
        self.assertEqual(len(ticks), 10)
        self.assertAlmostEqual(result["exclusive_sim_s"]["gcdf_review"], 0.03)
        self.assertAlmostEqual(result["exclusive_sim_s"]["ready_without_request"], 0.02)
        self.assertAlmostEqual(result["exclusive_sim_s"]["other"], 0.05)
        self.assertFalse(result["q1_pass"])
        self.assertEqual(
            resolve(p, {}, {"field.mode": "2"}, [], None, None)[0], "monitor_braking"
        )


if __name__ == "__main__":
    unittest.main()
