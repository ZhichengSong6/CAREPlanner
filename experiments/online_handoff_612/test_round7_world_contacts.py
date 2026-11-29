import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

from score_world_contacts import clock_coverage, packets, pair_kind, robot_roles
from watch_world_contacts import awaiting_first_packet
from install_contact_journal import install, close


class PhysicsJournalTest(unittest.TestCase):
    def test_plugin_deployment_preserves_source_world_and_shared_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary, world = root / "plugin.so", root / "world.sdf"
            binary.write_bytes(b"plugin")
            original_world = b'<sdf><world name="case014"/></sdf>'
            world.write_bytes(original_world)
            original = root / "original.launch"
            original.write_text('<arg name="extra_gazebo_args" value="--seed $(optenv CARE_SIM_SEED 0)"/>')
            launch = root / "src/arm_description/launch/gazebo_maixsense_world.launch"
            launch.parent.mkdir(parents=True)
            launch.symlink_to(original)
            _, meta = install(root, binary, root / "raw", world, "test")
            self.assertIn("-s " + str(binary), launch.read_text())
            self.assertNotIn("-s " + str(binary), original.read_text())
            self.assertEqual(world.read_bytes(), original_world)
            self.assertEqual(json.loads(meta.read_bytes())["world"], "case014")
            close(meta)
            record = json.loads(meta.read_bytes())
            self.assertGreaterEqual(record["end_wall_ns"], record["start_wall_ns"])

    def test_subscriber_acknowledgement_alone_triggers_reconnection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(awaiting_first_packet(root, 1.0))
            (root / "contacts.pbstream").touch()
            self.assertTrue(awaiting_first_packet(root, 8.1))
            (root / "contacts.pbstream").write_bytes(struct.pack("<I", 2) + b"ab")
            self.assertFalse(awaiting_first_packet(root, 20.0))

    def test_every_included_physics_tick_is_required(self):
        self.assertTrue(clock_coverage(100, 140, 10, {100, 110, 120, 130, 140})
                        ["whole_physics_window_observed"])
        part = clock_coverage(101, 149, 10, {100, 110, 130, 140, 150})
        self.assertEqual(part["missing_intervals_ros_ns"], [[120, 120]])
        self.assertEqual(part["max_internal_gap_ns"], 20)
        self.assertFalse(part["whole_physics_window_observed"])
        self.assertFalse(clock_coverage(101, 109, 10, set())["whole_physics_window_observed"])

    def test_full_payload_and_truncated_tail(self):
        frame = struct.pack("<I", 3) + b"abc"
        self.assertEqual(list(packets(io.BytesIO(frame * 2))), [b"abc", b"abc"])
        for tail in (b"\x00", struct.pack("<I", 7) + b"abc"):
            with self.assertRaises(ValueError):
                list(packets(io.BytesIO(frame + tail)))

    def test_mount_sensor_on_moving_link_and_environment_contacts_separately(self):
        roles = robot_roles(b'''<robot><link name="world"/><link name="base_link"/>
            <link name="link1"/><link name="sensor"/>
            <joint type="fixed"><parent link="world"/><child link="base_link"/></joint>
            <joint type="revolute"><parent link="base_link"/><child link="link1"/></joint>
            <joint type="fixed"><parent link="link1"/><child link="sensor"/></joint></robot>''')
        ground = "ground_plane::link::collision"
        fixed = "care_arm::base_link::flange"
        sensor = "care_arm::sensor::housing"
        box = "height_clutter_1::link::collision"
        self.assertEqual(pair_kind(ground, fixed, roles), "fixed_robot_ground_support")
        self.assertEqual(pair_kind(ground, sensor, roles), "environment_to_robot_moving")
        self.assertEqual(pair_kind(box, ground, roles), "environment_to_environment")
        self.assertIn("unclassified", pair_kind(ground, "care_arm::missing::collision", roles))


if __name__ == "__main__":
    unittest.main()
