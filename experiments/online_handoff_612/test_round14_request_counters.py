import importlib.util,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch


class RequestCounters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).with_name('handoff_data.py')
        with patch.dict(os.environ,CARE_612_ANALYSIS_TMP=tempfile.gettempdir()):
            spec=importlib.util.spec_from_file_location('round14_handoff_test',path);cls.module=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.module)

    def test_normal_refresh_suppression_does_not_shift_later_ids(self):
        classify=self.module.counter_dispositions
        self.assertEqual(classify([11],0,0,set(),new_suppressed=1),['suppressed'])
        self.assertEqual(classify([22],1,0,set()),['accepted'])

    def test_mixed_snapshot_keeps_unknown_identity(self):
        self.assertEqual(self.module.counter_dispositions([11,22],1,0,set(),new_suppressed=1),['ambiguous_counter_receipt']*2)

    def test_existing_two_counter_cases_are_unchanged(self):
        classify=self.module.counter_dispositions
        self.assertEqual(classify([11,22],1,1,{22}),['accepted','busy'])
        self.assertEqual(classify([11,22],1,1,set()),['ambiguous_counter_receipt']*2)


if __name__=='__main__':unittest.main()
