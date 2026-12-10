"""Real missing-carried merge plus unchanged old receipt and adverse cases."""
import copy,json,unittest
from common32 import OUT
from native_filter_cover import recover_uncarried,recover


class FilterCoverTests(unittest.TestCase):
    def setUp(self):
        folder=OUT/'windows/c642rfg20015e1/viscdf_audit'
        self.filters={(r['pid'],r['sequence']):r for p in folder.glob('filters_*.jsonl') for r in map(json.loads,p.open())}
        rows=[r for p in folder.glob('selected_*.jsonl') for r in map(json.loads,p.open())]
        self.row=next(r for r in rows if r['selected_sequence']==8)
        self.old=next(r for r in rows if r['selected_sequence']==7)

    def test_actual_unique_original_queries(self):
        proof=recover_uncarried(self.row,self.filters)
        self.assertEqual([r['sequence'] for r in proof['producer_identities']],[25,27])
        self.assertFalse(proof['direct_carried_identity_available'])
        self.assertFalse(proof['simultaneous_map_or_decision_provenance_claimed'])

    def test_wrong_pose_head_time_or_missing_target_fail(self):
        for key,value in [('q',[1.]*7),('selected_sensor',7),('monotonic_ns',1),('points',[[9.,9.,9.]])]:
            bad=copy.deepcopy(self.row);bad[key]=value;self.assertIsNone(recover_uncarried(bad,self.filters))

    def test_ambiguity_is_not_chosen_by_time(self):
        filters=copy.deepcopy(self.filters);original=copy.deepcopy(filters[(self.row['pid'],27)])
        original['sequence']=999;filters[(original['pid'],999)]=original
        self.assertIsNone(recover_uncarried(self.row,filters))

    def test_old_carried_receipt_unchanged(self):
        self.assertIsNone(recover_uncarried(self.old,self.filters))
        self.assertEqual(self.old['analytical_filters'],self.filters[(self.old['pid'],25)])
        self.assertIsNotNone(recover(self.old,self.filters))


if __name__=='__main__':unittest.main()
