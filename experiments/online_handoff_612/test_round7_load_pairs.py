import tempfile
import unittest
from pathlib import Path

from audit_round7_load_pairs import normalized_artifact, sha


class LoadPairIdentityTest(unittest.TestCase):
    def test_wrapper_relocation_keeps_target_and_arguments(self):
        name = "devel/setup.bash"
        with tempfile.TemporaryDirectory() as folder:
            hashes = []
            for tag, command in (("original", "true"), ("repeat", "true"), ("altered", "false")):
                root = Path(folder) / tag
                path = root / name
                path.parent.mkdir(parents=True)
                content = f"cd {root}/run && {command}\n".encode()
                path.write_bytes(content)
                hashes.append(normalized_artifact(path, sha(content), root, name))
        self.assertNotEqual(hashes[0]["archive_sha256"], hashes[1]["archive_sha256"])
        self.assertEqual(hashes[0]["comparable_sha256"], hashes[1]["comparable_sha256"])
        self.assertNotEqual(hashes[1]["comparable_sha256"], hashes[2]["comparable_sha256"])

    def test_source_is_not_rewritten_and_stale_manifest_cannot_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "planner.cpp"
            content = str(root).encode()
            path.write_bytes(content)
            self.assertEqual(normalized_artifact(path, sha(content), root, path.name)["comparable_sha256"],
                             sha(content))
            with self.assertRaisesRegex(ValueError, "deployed file"):
                normalized_artifact(path, "invalid", root, path.name)


if __name__ == "__main__":
    unittest.main()
