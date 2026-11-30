import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from round11_known_ground import ground_mode
from round11_protocol import GROUND_FILE, GROUND_FLAGS, GROUND_PATHS
from round11_runtime import C_FLAGS, c5_flags, effective_controls, geometry_recording, install_registration
from run_round11_b import c5_receipt, gates, tag_for
from run_baseline import refresh_registered_paths
from run_round8_regression import digest
from round11_dual_clock import ClockPairs


class StagingTests(unittest.TestCase):
    def test_c5_review_client_checks_source_and_both_catkin_entries(self):
        from round11_runtime import register_review_client

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "cpp_forbidden_voxel_gpu_shadow_node"
            rel = Path("devel/lib/care_collision_cdf") / name
            public = root / "runtime" / rel
            private = root / "runtime/devel/.private/care_collision_cdf/lib/care_collision_cdf" / name
            original, frozen = root / "baseline" / name, root / "native" / name
            for entry in (original, frozen, public, private):
                entry.parent.mkdir(parents=True)
                entry.write_bytes(b"historical" if entry == original else b"review-priority")
            frozen_build = dict(binaries={str(rel): dict(file=str(frozen), sha256=digest(frozen))})
            initial = dict(client_binary=str(original), client_binary_sha256=digest(original))
            received = dict(initial)
            register_review_client(received, root / "runtime", frozen_build)
            self.assertEqual(received, dict(client_binary=str(public), client_binary_sha256=digest(frozen)))
            with self.assertRaises(ValueError):
                register_review_client(dict(initial, client_binary_sha256=digest(frozen)), root / "runtime", frozen_build)
            private.write_bytes(b"wrong file")
            with self.assertRaises(ValueError):
                register_review_client(dict(initial), root / "runtime", frozen_build)

    def test_historical_box_schema_observes_the_actual_registered_sdf(self):
        from round11_runtime import historical_box_scene

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "detour.world"
            path.write_text("<sdf><world><model name='care_static_box'><static>true</static>"
                            "<pose>.325 -.05 .375 0 0 0</pose><link><collision><geometry><box>"
                            "<size>.12 .12 .12</size></box></geometry></collision></link></model></world></sdf>")
            spec = dict(world=str(path), world_sha256=digest(path),
                        box=dict(center_m=[.325,-.05,.375], size_m=[.12]*3))
            view = historical_box_scene(spec)
            self.assertEqual(view["obstacles"], [dict(spec["box"], name="care_static_box", kind="box", yaw_rad=0.)])
            with self.assertRaises(ValueError):
                historical_box_scene(dict(spec, box=dict(spec["box"], size_m=[.10]*3)))

    def test_c5_requires_formal_choice_and_actual_intervention_processes(self):
        from round11_live_identity import C5_PUBLISHERS
        from run_round8_regression import STUDY

        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            run = workspace / "win"
            directory = workspace / STUDY / "612_round11"
            evidence = directory / "c"
            evidence.mkdir(parents=True)
            expected = dict.fromkeys(C_FLAGS, "true")
            (evidence / "c5_release.json").write_text(json.dumps(dict(authorized=True, environment=expected)))
            diagnosis = evidence / "stage_comparison.json"
            diagnosis.write_text(json.dumps(dict(formal_B5_margin_activation=dict(margin_is_principal=None))))
            with self.assertRaises(ValueError):
                c5_flags(workspace)
            diagnosis.write_text(json.dumps(dict(formal_B5_margin_activation=dict(margin_is_principal=True))))
            self.assertEqual(c5_flags(workspace), expected)
            native = directory / "b/build/G2_H1_cap_C"
            native.mkdir(parents=True)
            monitor = "src/egocentric_arm_planner/scripts/request_invariant_node.py"
            (native / "native.json").write_text(json.dumps(dict(binaries={
                "devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node": {"sha256": "planner"},
                "devel/lib/care_collision_cdf/cpp_forbidden_voxel_gpu_shadow_node": {"sha256": "gcdf"},
            }, changed_sources={monitor: "watcher"})))
            measurements = dict(c5_topic_publishers={t:[n] for t,n in C5_PUBLISHERS.items()}, nodes={
                "/local_sparse_scp_planner_node": dict(environment=expected, executable_sha256="planner"),
                "/c5_4_local_scp_cdf_selector": dict(environment=expected, executable_sha256="gcdf"),
                "/care_request_invariant": dict(environment=expected, scripts={
                    str(run / "baseline/fixed/runtime" / monitor): "watcher"}),
            })
            row = dict(pipeline="G2_H1_cap_C")
            self.assertEqual(c5_receipt(workspace, run, measurements, row)["errors"], [])
            measurements["nodes"]["/c5_4_local_scp_cdf_selector"]["executable_sha256"] = "other"
            self.assertEqual(c5_receipt(workspace, run, measurements, row)["errors"],
                             ["c5_active_contract_c5_4_local_scp_cdf_selector"])

    def test_actual_gl_identity_and_registered_render_mode_are_separate(self):
        from run_round8_regression import STUDY

        with TemporaryDirectory() as tmp:
            d = Path(tmp) / STUDY / "612_round11/a"
            d.mkdir(parents=True)
            grant = dict(
                qualified=True, renderer="NVIDIA RTX", launch_env={"CARE_RENDERER": "hardware"},
                depth_equivalence_passed=True, map_equivalence_passed=True, rgb_zero_subscribers=True,
            )
            node = d / "gate.json"
            node.write_text(json.dumps(grant))
            row = dict(stage="b", pipeline="611")
            self.assertEqual(gates(Path(tmp), row)["renderer"], "NVIDIA RTX")
            grant["launch_env"]["CARE_RENDERER"] = "software"
            node.write_text(json.dumps(grant))
            with self.assertRaises(ValueError):
                gates(Path(tmp), row)

    def test_manifest_refreshes_both_references_after_clock_installation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            current = root / ".runtime_tmp/tag/baseline/fixed/runtime"
            rel = Path("scripts/run_phase_c4_4_verified_regime_smoke.sh")
            (current / rel).parent.mkdir(parents=True)
            (current / rel).write_text("final")
            old = Path(
                "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
            )
            obj = dict(
                files=[dict(path=str(old / rel), sha256="old")],
                entry_files=[
                    dict(path=str(current.relative_to(root) / rel), sha256="middle")
                ],
            )
            refresh_registered_paths(obj, root, current, [rel], digest)
            for rows in obj.values():
                self.assertEqual(
                    rows,
                    [
                        dict(
                            path=str((current / rel).relative_to(root)),
                            sha256=digest(current / rel),
                        )
                    ],
                )

    def test_dual_clock_does_not_extrapolate_an_unrecorded_endpoint(self):
        c = ClockPairs(
            [{"clock_ns": r, "monotonic_ns": 2 * r + 5} for r in (10, 20, 30)]
        )
        self.assertEqual(c.interval(15, 25)["paired_rtf"], 0.5)
        with self.assertRaises(ValueError):
            c.interval(15, 31)

    def test_independent_seed_world_and_actual_ground_source(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            runtime = folder / "baseline/fixed/runtime"
            (runtime / GROUND_FILE).parent.mkdir(parents=True)
            (runtime / GROUND_FILE).write_text("survey geometry")
            from run_round8_regression import STUDY
            cert = folder / STUDY / "612_round11/b/modern_ground"
            cert.mkdir(parents=True)
            physical = runtime / "src/arm_description/urdf/Arm.urdf"
            physical.parent.mkdir(parents=True)
            physical.write_text("registered 26 primitives")
            model = cert / "known_ground_geometry.json"
            model.write_bytes((runtime / GROUND_FILE).read_bytes())
            record = dict(sha256=digest(model), urdf_sha256=digest(physical), bodies=[{} for _ in range(26)])
            (cert / "geometry_receipt.json").write_text(json.dumps(record))
            (cert / "native_python_probe.json").write_text(json.dumps(dict(
                sha256=digest(model), both_pass_count=2, poses=2, maximum_native_python_difference_m=0,
            )))
            (runtime.parent / "scenes.json").write_text(
                '{"configurations":{"baseline":{}}}'
            )
            wrapper = folder / "baseline/run_full48.py"
            orig = "import json\nfrom pathlib import Path\nO = Path(__file__).parent\ndef capture():\n    def environment():\n        env={'CARE_ANALYTIC_GROUND_APPLY':'false'}\n        return env\n    return environment()\n"
            wrapper.write_text(orig)
            row = dict(
                stage="b",
                group="B3",
                case="014",
                scene="baseline",
                seed=2026112620,
                pipeline="611",
                known_ground=True,
                repeat=2,
            )
            window = {"tag": tag_for(row, 1)}
            install_registration(folder, folder, window, row)
            scope = {"__file__": str(wrapper)}
            exec(compile(ast.parse(wrapper.read_text()), str(wrapper), "exec"), scope)
            plan = scope["capture"]()
            self.assertEqual(
                {k: plan[k] for k in GROUND_FLAGS}, dict.fromkeys(GROUND_FLAGS, "true")
            )
            self.assertTrue(ground_mode(plan)["enabled"])
            self.assertEqual(plan["CARE_HANDOFF_TIMING"], "false")
            self.assertEqual(plan["CARE_UNIFIED_MARGIN"], "false")
            self.assertEqual(plan["CARE_GCDF_REVIEW_PRIORITY"], "false")
            self.assertEqual(
                (window["case"], window["seed"], window["configuration"]),
                ("014", 2026112620, "baseline"),
            )
            row["known_ground"] = False
            off = effective_controls(row, runtime)
            self.assertEqual(set(off["remove"]), set(GROUND_PATHS))
            self.assertFalse(ground_mode(off["environment"])["enabled"])
            self.assertEqual(tag_for(row, 3), "c621b3014e2retry2")

    def test_source_recorder_keeps_one_gate_and_separates_C5(self):
        old = (
            'setsid bash -lc "exec rosbag record -O geometry_observations.bag /clock /tf'
            ' __name:=phase_e_record_geometry" &\nREC_NAMES+=("/phase_e_record_geometry")\n'
        )
        new = (
            old
            + 'setsid python3 -B scripts/sensor_only_map_gate.py > out &\nREC_PIDS+=("$!")\n'
            'REC_NAMES+=("/sensor_only_map_gate")\nsetsid python3 -B scripts/valid_ray_node.py > out &\n'
            'REC_PIDS+=("$!")\nREC_NAMES+=("/valid_interval_ray_adapter")\n'
        )
        for stage, phase, src in (
            ("b", True, old),
            ("b", False, new),
            ("c5", False, new),
        ):
            result = geometry_recording(src, phase, new, stage, legacy_maps=phase)
            self.assertEqual(result.count("scripts/sensor_only_map_gate.py"), 1)
            self.assertEqual(result.count("scripts/round11_live_identity.py"), 1)
            self.assertEqual(
                result.count("/care_planner/local_planner/hold_accounting"), 1
            )
            self.assertEqual(
                result.count("/care_planner/final_gcdf/priority_timing"),
                int(stage == "c5"),
            )
            self.assertEqual(
                result.count("/care_planner/confidence_map/points"), int(phase)
            )


if __name__ == "__main__":
    unittest.main()
