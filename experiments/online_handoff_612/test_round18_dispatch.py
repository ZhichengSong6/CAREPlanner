"""The deployment diagnostic branch can be erased without changing control AST."""
import ast,tempfile
from pathlib import Path
from unittest.mock import patch
from round18_runtime import install_dispatch_receipt

def test_dispatch_probe_erasure_preserves_all_decision_statements():
 source='''import os,json
class Node:
    def _admission_status_locked(self, entry, stage, tail=""):
        if stage in ("gcdf", "vbc"):
            entry["audit_started"] = True
        entry["stage"] = stage
'''
 with tempfile.TemporaryDirectory() as d:
  root=Path(d);p=root/'src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py';p.parent.mkdir(parents=True);p.write_text(source)
  install_dispatch_receipt(root);tree=ast.parse(p.read_text())
  f=tree.body[-1].body[0];assert isinstance(f.body[0],ast.If)
  probe=f.body.pop(0);assert 'CARE_AUDIT_SNAPSHOT_RECORD' in ast.unparse(probe.test) if hasattr(ast,'unparse') else True
  assert ast.dump(tree)==ast.dump(ast.parse(source))
