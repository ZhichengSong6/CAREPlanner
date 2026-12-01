from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from round15_request_transport import check_source,stage


class RecoveryTransport(TestCase):
    def test_disabled_staging_changes_nothing(self):
        with TemporaryDirectory() as d:
            p=Path(d);self.assertEqual(stage(p),dict(enabled=False,changes=[]));self.assertEqual(list(p.iterdir()),[])

    def test_actual_recovery_source_and_old_bool_source_are_distinguished(self):
        source=Path(__file__).resolve().parents[2]/'src/egocentric_arm_planner/scripts/request_invariant_node.py'
        text=source.read_text();self.assertGreater(check_source(text),0)
        old=text.replace('topic + "/invariant" if self.recovery_enabled else topic','topic').replace('Header if self.recovery_enabled else Bool','Bool')
        with self.assertRaises(ValueError):check_source(old)
