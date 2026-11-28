#!/usr/bin/env python3
import json
import threading
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/care_visibility_cdf/scripts"))
from viewpoint_goal import ViewpointRuntime, frontier_cell, match_update, read_grid
from local_chain_rays import ORIGIN, CELL, cell_center


class ViewpointEvidenceTest(unittest.TestCase):
    def test_nearest_live_unknown_in_corridor(self):
        near,far,spurious=(19,19,12),(23,19,12),(25,25,4)
        state=np.zeros((40,40,30),np.uint8)
        history=[{near,far,spurious}]
        args=(history,set(),{"state":state},np.array([0,0,.6]),np.array([.5,0,.6]),np.array([0,0,.6]))
        self.assertEqual(frontier_cell(*args),near)
        state[near]=1
        self.assertEqual(frontier_cell(*args),far)
        self.assertIsNone(frontier_cell(*args,requested=spurious))

    def test_distinct_native_sources_with_no_r1_waypoint(self):
        view=ViewpointRuntime.__new__(ViewpointRuntime);view.lock=threading.RLock()
        near,far=(19,19,12),(23,19,12)
        source=[{"stamp":51,"vbc":[near],"soft_gcdf":[far]}]
        view.frontiers_cb(SimpleNamespace(data=json.dumps(source)))
        view.active={"id":123,"token":"care_viewpoint_v1_2_51_123","ended":False}
        view.publication({"points":[]},{"observation_token":"a_different_r1_target"})
        self.assertFalse(view.active["ended"])
        self.assertEqual(view.sources[(51,near)],["vbc"])
        self.assertEqual(view.sources[(51,far)],["soft_gcdf"])
        self.assertEqual(frontier_cell(list(view.history.values()),{near},{"state":np.zeros((40,40,30))},
                                      np.array([0,0,.6]),np.array([.5,0,.6]),np.array([0,0,.6])),far)

    def test_map_writer_row_matches_original_packet(self):
        cell=(19,19,12)
        dtype=[(k,"f4") for k in ("x","y","z","origin_x","origin_y","origin_z")]
        dtype += [(k,"u4") for k in ("hit","sensor_id","source_stamp_sec","source_stamp_nsec")]
        rays=np.zeros(1,dtype=dtype)
        rays["origin_x"]=-.20;rays["x"]=.23;rays["origin_z"]=rays["z"]=cell_center(cell)[2]
        rays["hit"]=1;rays["source_stamp_sec"]=2;rays["sensor_id"]=3
        event=dict(filtered_sha="valid",source_ns=2*10**9,fused_ns=2001000000,
                   map_ns=2005000000,sensor=3,row=0,revision=4,instance="native",state="free")
        args=(event,("original",rays),("valid",rays.copy()),{"original"},cell)
        self.assertEqual(match_update(*args)["ray_kind"],"traversal")
        event["state"]="occupied";self.assertIsNone(match_update(*args))
        rays["x"]=0.
        args=(event,("original",rays),("valid",rays.copy()),{"original"},cell)
        self.assertEqual(match_update(*args)["ray_kind"],"terminal")
        self.assertIsNone(match_update(*args[:3],{"different_packet"},cell))
        event["filtered_sha"]="wrong";self.assertIsNone(match_update(*args))

    def test_prerequisite_requires_a_live_node_response(self):
        from unittest.mock import MagicMock
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/online_handoff_612"))
        from check_live_ros_node import check
        proxy=MagicMock()
        endpoint=proxy.return_value.__enter__.return_value
        endpoint.lookupNode.return_value=(1,"","http://node:5000")
        endpoint.getPid.return_value=(1,"",125)
        self.assertEqual(check("http://master","/guard",.2,proxy)["pid"],125)
        endpoint.getPid.return_value=(-1,"",0)
        self.assertFalse(check("http://master","/guard",.05,proxy)["ready"])

    def test_gpu_packet_preserves_grid_stamp_indices_and_deadline(self):
        from viewpoint_gpu_process import wire_request,decode
        state=np.arange(24,dtype=np.uint8).reshape((3,4,2))[:,::2]
        meta=dict(state=state,origin=ORIGIN,stamp_ns=347,resolution=.05,frame="base_link")
        h,frozen=decode(wire_request(18,meta,np.zeros(7),(1,1,1),123.5))
        self.assertEqual((h["id"],h["deadline"],frozen["stamp_ns"]),(18,123.5,347))
        np.testing.assert_array_equal(frozen["state"],state)

    def test_native_grid_preserves_axis_order(self):
        nz=4;step=32+nz;row=step*3
        data=bytearray(2*row)
        data[:32]=np.r_[ORIGIN,CELL].astype("<f8").tobytes()
        data[row+2*step+32+3]=2
        msg=SimpleNamespace(fields=[SimpleNamespace(name="state",offset=32,count=nz)],
            header=SimpleNamespace(frame_id="base_link",stamp=SimpleNamespace(to_nsec=lambda:123)),
            height=2,width=3,is_bigendian=False,point_step=step,row_step=row,data=data)
        self.assertEqual(read_grid(msg)["state"][1,2,3],2)


if __name__=="__main__":unittest.main()
