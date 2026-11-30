import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

import numpy as np
from test_round12_ray_evidence import cloud
from ray_evidence import array, free_sample_points
from route_diagnostics import route_call, route_empty
from round13_qp_conflicts import conflicts


class Routes(unittest.TestCase):
    def test_no_return_and_self_segments_use_half_open_lattice(self):
        packet=cloud([[0,0,.6],[.2,0,.6],[0,0,.3]],[0,0,1])
        rays=array(packet)
        values=np.zeros(3,dtype=rays.dtype.descr+[('evidence_kind','u1')])
        for name in rays.dtype.names: values[name]=rays[name]
        values['evidence_kind']=[2,1,0]
        before=free_sample_points(values)
        after=free_sample_points(values,all_free=True)
        self.assertTrue(np.all(before[:,2]<.275))
        self.assertTrue((after[:,0]>.1).any())
        self.assertFalse(np.any(np.all(after==[0,0,.6],axis=1)))
        guarded=free_sample_points(values,all_free=True,near_guard=True)
        self.assertTrue(np.any(np.all(after==np.array([.2,0,.6],dtype=np.float32).astype(float),axis=1)))
        self.assertFalse(np.any(np.all(guarded==np.array([.2,0,.6],dtype=np.float32).astype(float),axis=1)))
        values['evidence_kind']=[99,99,0]
        np.testing.assert_array_equal(before,free_sample_points(values,all_free=True))

    def test_recording_cannot_change_return_value_or_raise(self):
        owner=SimpleNamespace(node=SimpleNamespace(_trace_observation=Mock(side_effect=RuntimeError)))
        @route_call
        def attempt(owner):
            return route_empty(owner,'no_live_cells',[])
        for enabled in ('true','false'):
            with patch.dict(os.environ,CARE_ROUTE_DIAGNOSTICS=enabled):
                self.assertEqual(attempt(owner),[])

    def test_render_near_changes_only_tof_clip_and_cutoff(self):
        path=Path(__file__).resolve().parents[2]/'src/arm_description/scripts/render_sensor_urdf.py'
        spec=importlib.util.spec_from_file_location('render',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        original=path.parents[1]/'urdf/Arm.urdf'
        raw=original.read_bytes()
        self.assertEqual(module.render(raw),raw)
        from xml.etree import ElementTree as ET
        lower=ET.fromstring(module.render(raw,tof_render_near=.02))
        sensors=[x for x in lower.findall('./gazebo/sensor') if x.get('name','').endswith('_tof_sensor')]
        self.assertEqual(len(sensors),8)
        for sensor in sensors:
            self.assertEqual(float(sensor.find('./camera/clip/near').text),.02)
            self.assertEqual(float(sensor.find('./plugin/pointCloudCutoff').text),.02)
            self.assertEqual(float(sensor.find('./camera/clip/far').text),.75)

    def test_too_close_finite_pixel_does_not_become_no_return(self):
        from valid_ray_node import convert
        output=convert(cloud([[0,0,.03],[0,0,.1]],[1,2]),np.array([[0,0,1],[0,0,1]]),no_return_free=True)
        self.assertEqual(output.width,0)

    def test_prearm_control_is_diagnostic_only_and_default_off(self):
        from sensor_only_map_gate import diagnostic_prearm_enabled,may_forward_packet
        self.assertFalse(diagnostic_prearm_enabled({}))
        with self.assertRaises(RuntimeError):diagnostic_prearm_enabled({'CARE_DIAGNOSTIC_PREARM_RAYS':'true'})
        self.assertTrue(diagnostic_prearm_enabled({'CARE_DIAGNOSTIC_PREARM_RAYS':'true','CARE_DIAGNOSTIC_RUN':'true'}))
        self.assertFalse(may_forward_packet(False,False,100,None))
        self.assertTrue(may_forward_packet(False,True,100,None))
        for prearm in (False,True):
            self.assertFalse(may_forward_packet(True,prearm,99,100))
            self.assertTrue(may_forward_packet(True,prearm,100,100))

    def test_cross_prearm_requires_the_actual_map_gate_edges(self):
        from round13_cross_ready import wiring_ready
        topic='/care_planner/perception/'
        pubs={topic+'task_tof_ray_observations':['/sensor_only_map_gate'],topic+'valid_interval_tof_rays':['/valid_interval_ray_adapter']}
        subs={topic+'tof_ray_observations':['/sensor_only_map_gate'],topic+'task_tof_ray_observations':['/valid_interval_ray_adapter'],topic+'valid_interval_tof_rays':['/confidence_map_node']}
        self.assertTrue(wiring_ready(pubs,subs,topic+'valid_interval_tof_rays'))
        self.assertFalse(wiring_ready(pubs,subs,topic+'tof_ray_observations'))
        subs[topic+'tof_ray_observations']=[]
        self.assertFalse(wiring_ready(pubs,subs,topic+'valid_interval_tof_rays'))

    def test_minimal_conflict_is_replayable(self):
        problem=dict(G=dict(shape=[1,1],coo=[[0,0,1]]),A=dict(shape=[0,1],coo=[]),
                     h_l=[2.],h_u=[1e30],x_l=[-1e30],x_u=[1.],cdf_rows=[],b=[],query_stamp_ns=1)
        result=conflicts(problem)
        self.assertFalse(result['feasible'])
        self.assertEqual(len(result['conflicts']),2)


if __name__=='__main__':unittest.main()
