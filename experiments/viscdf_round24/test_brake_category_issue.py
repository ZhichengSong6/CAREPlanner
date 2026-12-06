"""Lost category labels require explicit user acceptance and actual predicates."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from round24_common import TMP,save,sha
import qualify_records as qualification

class CategoryIssue(unittest.TestCase):
    def test_unavailable_is_not_zero_or_accepted_without_bound_raw_records(self):
        with tempfile.TemporaryDirectory(dir=TMP)as temp:
            root=Path(temp);folder=root/'window';folder.mkdir()
            result=dict(stack='F+M',monitor_brakes=1,brake_categories={str(i):None for i in range(1,8)})
            with patch.object(qualification,'OUT',root):
                self.assertEqual(qualification.brake_column(result,folder),(False,None))
                save(root/'authorization_updates/20261206_user_decisions.json',dict(brake_categories=dict(action='record_missing_definitions_preserve_raw_triggers_without_inventing_categories')))
                raw=folder/'TB2_brake_raw_causes.json';save(raw,dict(episode_count=1,episodes=[dict(callbacks=1,predicate_records=[dict(pid=12,seq=34,begin=56,end=57,sim=100,owner=99,stage=9,kind=4)])]))
                result['TB2_brake_raw_causes_sha256']=sha(raw)
                status,issue=qualification.brake_column(result,folder)
                self.assertEqual(status,'user_accepted_unavailable');self.assertIsNotNone(issue)
                raw.write_text('{}')
                self.assertEqual(qualification.brake_column(result,folder),(False,None))

if __name__=='__main__':unittest.main()
