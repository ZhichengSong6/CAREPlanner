import json
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from run_round9_directed import digest, prediction_receipt


class PredictionRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        out=self.root/"i4/directed_predictions";out.mkdir(parents=True)
        frozen=self.root/"i2/final/profiles";frozen.mkdir(parents=True)
        name="c617g5finalclutter1_16937.json"
        self.spec=self.root/"q1_star.json"
        self.spec.write_text(json.dumps(dict(q1_star=[0]*7,suggested_cell=dict(flat=16937))))
        self.curve=frozen/name
        state_sha=hashlib.sha256(bytes(20000)).hexdigest()
        self.curve.write_text(json.dumps(dict(path_id="path",map_ns=3,map_sha256=state_sha,
            envelope_sha256="table",vertices=[[.1]*7,[0]*7])))
        self.pred=out/name
        ledger=out/"packets";ledger.write_bytes(b"physical source")
        maps=out/"maps.npz";init=np.zeros(20000,dtype=np.uint8);end=init.copy();end[16937]=1
        times=np.full((1,20000),np.nan);times[0,16937]=2.
        np.savez(maps,initial=init,at_end_of_window=end[None,:],first_known_by_cell_s=times)
        self.data=dict(tag="c617g5finalclutter1", target_flat=16937, maps=maps.name,maps_sha256=digest(maps),
            packet_ledger=ledger.name,packet_ledger_sha256=digest(ledger),rule_order=["native25"],
            first_target_writes=dict(native25=dict(first_predicted_fused_s=2.,first_source_s=1.99)),
            final_target_by_rule=[1],source_clock_sha256="clock",physical_heads=8,source_head_frames=80,
            initial_map_sha256=state_sha,complete_endpoint_view=True,complete_endpoint_view_fused_s=3.,
            fused_packets=10,horizon_s=20,motion_prefix_duration_s=2.8,
            source_curve=dict(file=name,sha256=digest(self.curve),map_sha256=state_sha,map_ns=3,
                path_id="path",envelope_sha256="table",qualification=dict(service_certified=True,library_sha256="lib")))

    def freeze(self):
        self.pred.write_text(json.dumps(self.data))
        return prediction_receipt(self.root,"c",1,self.spec,"table","lib")

    def test_precomputed_native_fusion_clock_not_individual_sensor(self):
        self.assertEqual(self.freeze()["first_predicted_fused_s"],2.)

    def test_prediction_must_belong_to_final_curve(self):
        self.data["source_curve"]["sha256"]="earlier development profile"
        with self.assertRaises(ValueError):self.freeze()

    def test_unknown_to_known_cannot_be_labelled_no_write(self):
        self.data["first_target_writes"]["native25"]=None
        with self.assertRaises(ValueError):self.freeze()

    def test_incomplete_physical_clock_cannot_establish_absence(self):
        self.data["complete_endpoint_view"]=False
        with self.assertRaises(ValueError):self.freeze()

