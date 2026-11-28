#!/usr/bin/env python3
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/care_visibility_cdf/scripts"))
from candidate_replacement_runtime import CandidateReplacement


class ReplacementFinishReceipt(unittest.TestCase):
    def test_budget_off_preserves_wire_format_and_budget_on_attaches_identity(self):
        request = dict(request_id=7, reason="final_vbc_repeat", offered_wall=time.monotonic(),
                       active_id=3, event={"observation_token":"old"})
        grant = dict(mode_epoch="9", query_stamp_ns="1234")
        legacy = "action=finish request_id=7 new_token=none generation_result=generation_expired"
        for switch, expected in (("false", legacy), ("true", legacy +
                " mode_epoch=9 query_stamp_ns=1234 observation_token=old obligation_id=3")):
            with self.subTest(switch=switch), patch.dict(os.environ,
                    {"CARE_REPLACEMENT_LOCAL_DIRECTION_CONTRACT":"false", "CARE_REPLACEMENT_BUDGET_V3":switch}):
                runtime = CandidateReplacement.__new__(CandidateReplacement)
                sent = []
                runtime.send = sent.append
                runtime.log = lambda *_args, **_kw: None
                runtime._finish_generation(request, grant, "generation_expired", {})
                self.assertEqual(sent, [expected])


if __name__ == "__main__":
    unittest.main()
