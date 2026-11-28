#!/usr/bin/env python3
"""Check directly runnable checkout entry points used by CLI tools and roslaunch."""
import ast
import os
from pathlib import Path
import unittest
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]


def entry_points(root):
    packages = [p.parent for p in (root / "src").glob("*/package.xml")]
    paths = [p for directory in [root, *packages] for p in (directory / "scripts").glob("*.py")]
    launches = set()
    for package in packages:
        for launch in (package / "launch").rglob("*.launch"):
            for node in ElementTree.parse(launch).iter("node"):
                name = node.get("type", "")
                if name.endswith(".py"):
                    launches.add((node.get("pkg"), name))
    for path in sorted(paths):
        source = path.read_text()
        # Several historical command-line tools parse their arguments at module scope.
        statements = [n for n in ast.parse(source, filename=str(path)).body
                      if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        has_main = any(isinstance(n, ast.If) and "__main__" in ast.dump(n.test) for n in statements)
        parses_arguments = any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                               and c.func.attr == "parse_args" for n in statements for c in ast.walk(n))
        if (source.startswith("#!") or has_main or parses_arguments
                or (path.parent.parent.name, path.name) in launches):
            yield path


class EntryPermissions(unittest.TestCase):
    def test_all_entry_points_can_be_executed(self):
        paths = list(entry_points(ROOT))
        self.assertIn(ROOT / "src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py", paths)
        errors = [str(path.relative_to(ROOT)) for path in paths
                  if not os.access(path, os.X_OK) or not path.read_bytes().startswith(b"#!")]
        self.assertEqual(errors, [], "Fix the interpreter line and the Git executable bit for each listed entry")


if __name__ == "__main__":
    unittest.main()
