import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from round11_protocol import GROUND_FILE
from round11_runtime import effective_controls
from run_round8_regression import STUDY, digest, load, save
from run_round11_b import native_manifest, tag_for
from run_round11_c5r import ORIGINAL, PIPELINE, PLANNER, PLANNER_ENTRY, SOURCES, freeze, register, validate_release
from run_round11_series import selected_rows


class RevisedTrialTests(unittest.TestCase):
    def make_reference(self, root):
        stage = root / STUDY / "612_round11"
        base = root / ".runtime_tmp/c621_build" / ORIGINAL
        tree = base / "tree"
        original = base / "native" / PLANNER
        original.parent.mkdir(parents=True)
        original.write_bytes(b"previous executable")
        old = {}
        for rel in SOURCES | {"src/unmodified.cc"}:
            file = tree / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"parent")
            old[rel] = digest(file)
        save(tree / "round3_sources.json", dict(revision="parent", native_sha256=digest(original),
                                               files=old, additional_files=sorted(old)))
        save(base / "safety/build.json", dict(safety="original"))
        save(stage / "b/build" / ORIGINAL / "native.json", dict(
            pipeline=ORIGINAL, source_tree=str(tree), changed_sources=old,
            binaries={PLANNER_ENTRY: dict(file=str(original), sha256=digest(original))}))
        rows = [dict(stage="c5", group="C5", kind="main" if scene == "baseline" else "liveness",
                     pipeline=ORIGINAL, case="014", seed=2026112620, known_ground=False, repeat=n, scene=scene)
                for n in (1, 2, 3) for scene in ("baseline", "height_clutter")]
        save(stage / "c5/preregistration.json", dict(rows=rows, simulation_budget_s=60, minimum_rtf=.9))
        save(stage / "c/c5_release.json", dict(authorized=True))
        for row in rows:
            tag = tag_for(row, 1)
            save(stage / "c5/attempts" / (tag + ".json"),
                 [dict(tag=tag, valid=True, registered=row, archive_sha256="archived-" + tag)])
        return stage, base, rows

    def test_registration_keeps_all_six_original_conditions_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage, _, originals = self.make_reference(root)
            rows = register(root)
            (root / GROUND_FILE).parent.mkdir(parents=True)
            (root / GROUND_FILE).write_text("{}")
            enabled = dict(CARE_REQUEST_INVARIANT="true", CARE_GCDF_REVIEW_PRIORITY="true",
                           CARE_SOLVER_MARGIN_CONSISTENT="true")
            for a, b in zip(originals, rows):
                self.assertEqual({k:a[k] for k in a if k not in ("group","pipeline")},
                                 {k:b[k] for k in a if k not in ("group","pipeline")})
                self.assertNotEqual(tag_for(a, 1), tag_for(b, 1))
                self.assertEqual(effective_controls(a, root, c5_flags=enabled),
                                 effective_controls(b, root, c5_flags=enabled))
                self.assertNotEqual(native_manifest(stage, a), native_manifest(stage, b))
            self.assertEqual(selected_rows(rows, "c5r"), rows)
            self.assertFalse((stage / "c5r/release.json").exists())

    def test_real_replay_and_immutable_parent_required_before_new_deployment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage, base, originals = self.make_reference(root)
            compiler = stage / "c/c4r"
            compiler.mkdir(parents=True)
            binary = compiler / PLANNER
            binary.write_bytes(b"new executable")
            sources = {}
            for rel in SOURCES:
                file = compiler / Path(rel).name
                file.write_bytes(b"repaired")
                sources[rel] = dict(file=str(file), sha256=digest(file))
            receipt = compiler / "native_build.json"
            save(receipt, dict(binary=str(binary), binary_sha256=digest(binary), revision="correction", sources=sources))
            gate = compiler / "replay_gate.json"
            save(gate, dict(qualified=False, native_build_sha256=digest(receipt)))
            with self.assertRaises(ValueError):
                freeze(root)
            self.assertFalse((stage / "c5r/native.json").exists())
            save(gate, dict(qualified=True, native_build_sha256=digest(receipt)))
            approved = freeze(root)
            self.assertEqual(len(approved["matched_archives"]), len(originals))
            self.assertNotEqual(approved["original_planner_sha256"], approved["planner_sha256"])
            self.assertEqual((base / "native" / PLANNER).read_bytes(), b"previous executable")
            new = load(stage / "c5r/native.json")
            self.assertEqual(new["pipeline"], PIPELINE)
            self.assertEqual((Path(new["source_tree"]) / "src/unmodified.cc").read_bytes(), b"parent")
            self.assertEqual(validate_release(root), approved)
            save(gate, dict(qualified=True, native_build_sha256="other"))
            with self.assertRaises(ValueError):
                validate_release(root)

    def test_arming_requires_three_matching_observed_owners(self):
        from round11_live_identity import await_c5r_processes, C5_PUBLISHERS
        from round11_runtime import require_revised_processes_before_arm

        for marker in ("            arm_pub = prepare_arm(args.required_recorder)",
                       "            arm_pub = prepare_arm(args.required_recorder, timeout_s=20)"):
            injected = require_revised_processes_before_arm(marker)
            self.assertLess(injected.index("await_c5r_processes(repo"), injected.index(marker))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            client = "devel/lib/care_collision_cdf/cpp_forbidden_voxel_gpu_shadow_node"
            script = "src/egocentric_arm_planner/scripts/request_invariant_node.py"
            spec = root / "native.json"
            save(spec, dict(binaries={PLANNER_ENTRY:dict(sha256="new"), client:dict(sha256="frozen")},
                            changed_sources={script:"monitor"}))
            flags = {k:"true" for k in ("CARE_REQUEST_INVARIANT", "CARE_GCDF_REVIEW_PRIORITY",
                                        "CARE_SOLVER_MARGIN_CONSISTENT")}
            owners = {"/local_sparse_scp_planner_node": dict(environment=flags,executable_sha256="old"),
                      "/c5_4_local_scp_cdf_selector": dict(environment=flags,executable_sha256="frozen"),
                      "/care_request_invariant": dict(environment=flags,scripts={str(root/script):"monitor"})}
            data = dict(nodes=owners, c5_topic_publishers={t:[n] for t,n in C5_PUBLISHERS.items()})
            save(root / "active_nodes.json", data)
            with self.assertRaises(ValueError):
                await_c5r_processes(root, root, spec, 0)
            owners["/local_sparse_scp_planner_node"]["executable_sha256"] = "new"
            save(root / "active_nodes.json", data)
            await_c5r_processes(root, root, spec, 0)
            self.assertEqual(load(root / "c5r_prearm.json")["errors"], [])

    def test_postwindow_stops_on_actual_floor_breach_or_changed_input_or_safety_owner(self):
        from run_round11_c5r import postcheck

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage, _, refs = self.make_reference(root)
            row = register(root)[0]
            previous = tag_for(refs[0], 1)
            src = stage / "c5/attempts" / (previous + ".json")
            old = load(src)
            old[0]["native_locked_prior_cells"] = [291]
            save(src, old)
            tag = tag_for(row, 1)
            matched = {tag: dict(tag=previous, archive_sha256=old[0]["archive_sha256"])}
            result = dict(tag=tag,archive_sha256="new",native_locked_prior_cells=[291],moving_contact_frames=0,
                          physics_ticks=60001,expected_physics_ticks=60001,c5_actual_controls=dict(errors=[]))
            measured = stage / "c5r/metrics" / tag
            save(stage / "c5r/timing" / tag / "c5r_prearm.json", dict(errors=[],measured_monotonic_ns=90))
            for distance, inputs, safety, expected in (
                (.005, True, True, []),
                (.0049, True, True, ["measured_unknown_clearance_below_5mm"]),
                (.019, False, True, ["different_registered_inputs"]),
                (.019, True, False, ["safety_owners_or_prearm_evidence_changed"]),
            ):
                with self.subTest(expected=expected):
                    floor = dict(archive_sha256="new",physical_frames=6000,d_min_m=distance,
                                 below_h_frames=int(distance < .005))
                    save(measured / "metrics.json", dict(S2_measured=floor, clock=dict(arm_monotonic_ns=110)))
                    with patch("run_round11_c5r.validate_release", return_value=dict(matched_archives=matched)), \
                         patch("run_round11_c5r.matched_inputs", return_value=dict(input_match=inputs,safety_match=safety)), \
                         patch("run_round11_c5r.subprocess.run"):
                        answer = postcheck(root,row,result)
                    self.assertEqual(answer["errors"],expected)
                    self.assertEqual(answer["qualified_to_continue"],not expected)


if __name__ == "__main__":
    unittest.main()
