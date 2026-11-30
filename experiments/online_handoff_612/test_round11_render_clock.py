import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
from round11_layer_probe import W
from round11_depth_equivalence import pixel_metrics
from round11_window_install import patch_watcher
from render_sensor_urdf import render
sys.path.insert(0,str(W/"scripts"))
from phase_e_window_clock import Receipt,TaskClock


class Round11SimulationBenchmark(unittest.TestCase):
    def test_only_the_six_rgb_nodes_are_optional(self):
        original=(W/"src/arm_description/urdf/Arm.urdf").read_bytes()
        self.assertEqual(render(original),original)
        before=ET.fromstring(original);after=ET.fromstring(render(original,False))
        for g in before.findall("gazebo"):
            for s in g.findall("sensor"):
                if s.get("type")=="camera":g.remove(s)
        def signature(node):
            return node.tag,node.attrib,(node.text or "").strip(),[signature(c) for c in node]
        self.assertEqual(signature(before),signature(after))
        sensors=after.findall("./gazebo/sensor")
        self.assertEqual([(s.get("type"),s.findtext("update_rate"),s.findtext("camera/image/width"),s.findtext("camera/image/height")) for s in sensors],
                         [("depth","30.0","240","335")]*8)

    def test_invalid_mask_disagreement_counts_against_union(self):
        a=np.array([[.2,np.nan,.5,.4,np.nan]],np.float64);b=np.array([[.2009,.4,.502,np.inf,np.nan]],np.float64)
        m,bad=pixel_metrics(a,b)
        self.assertEqual(m["valid_union"],4);self.assertEqual(m["bad"],3)
        self.assertEqual(np.flatnonzero(bad).tolist(),[1,2,3])

    def test_trace_and_wall_speed_do_not_change_simulated_decisions(self):
        def decisions(scale,enable_trace):
            clock=TaskClock("sim",60);clock.arm(1000000000)
            trace=Receipt.__new__(Receipt);trace.samples=[];trace.lock=threading.Lock()
            out=[]
            for t in (0,.01,1.,50.,59.99,60.,60.01):
                stamp=1000000000+round(t*1e9)
                if enable_trace:
                    trace.sample(SimpleNamespace(clock=SimpleNamespace(to_nsec=lambda:stamp)))
                out.append((clock.remaining(stamp,t/scale)>0,clock.accepts(stamp)))
            return out
        self.assertEqual(decisions(.5,True),decisions(1.,False))
        self.assertEqual(decisions(.5,False),decisions(.5,True))
        self.assertEqual(decisions(1,True)[-2:],[(False,True),(False,False)])

    def test_wall_clock_rollout_retains_old_deadline_and_watcher_patches_once(self):
        c=TaskClock("wall",60);c.arm(50);self.assertEqual(c.remaining(1000,30),30)
        src=(W/"scripts/wait_for_phase_d_goal.py").read_text()
        changed=patch_watcher(src);self.assertEqual(changed,patch_watcher(changed));compile(changed,"watcher","exec")


class FullTopicRecording(unittest.TestCase):
    def test_group_records_same_rows_as_official_echo_for_header_and_receipt_time(self):
        import io
        import tempfile
        import genpy
        from std_msgs.msg import Header, String
        from geometry_msgs.msg import PointStamped
        from rostopic import _str_plot, _str_plot_fields
        from phase_e_grouped_csv import TopicCsv
        rows=[PointStamped(header=Header(stamp=genpy.Time(12,4),frame_id="physical")),String(data="committed=1 raw=45")]
        with tempfile.TemporaryDirectory() as temporary:
            for i,msg in enumerate(rows):
                path=Path(temporary)/str(i)
                buffered=io.BytesIO();msg.serialize(buffered)
                raw=SimpleNamespace(_buff=buffered.getvalue(),_connection_header={"type":msg._type,"md5sum":msg._md5sum})
                sink=TopicCsv("/original",path)
                with patch("rospy.get_rostime",return_value=genpy.Time(20,8)):
                    sink.receive(raw);evidence=sink.finish()
                    expected="%"+_str_plot_fields(msg,"field",None)+"\n"+_str_plot(msg)+"\n"
                self.assertEqual(path.read_text(),expected);self.assertEqual(evidence["messages"],1)
                self.assertEqual(evidence["errors"],[])

    def test_worker_affinities_disjoint_and_preserve_every_topic_argument(self):
        from round11_recording_load import patch_recorder_load
        old=(W/"scripts/run_phase_c4_4_verified_regime_smoke.sh").read_text()
        if "rosbag record --bz2 --buffsize=512" not in old:
            old += '\nexec rosbag record --bz2 --buffsize=512 /clock /verified /measured'
        if 'if [[ "${CARE_MEASURED_PATH_REQUIRED:-}" == "true" ]]; then' not in old:
            old += '\nif [[ "${CARE_MEASURED_PATH_REQUIRED:-}" == "true" ]]; then\n  true\nfi'
        new=patch_recorder_load(old,{"gazebo":[2,3],"other":[0,1]})
        self.assertEqual([v for v in old.splitlines() if v.lstrip().startswith("record_topic ")],
                         [v for v in new.splitlines() if v.lstrip().startswith("record_topic ")])
        self.assertEqual(old.split("rosbag record --bz2 --buffsize=512")[1].splitlines()[0],
                         new.split("rosbag record --buffsize=2048")[1].splitlines()[0])
        self.assertIn("taskset -c 2,3 roslaunch",new)

    def test_full_isolation_retains_scientific_launcher_mask(self):
        from round11_recording_load import preserve_model_mask
        original='<launch><node launch-prefix="/usr/bin/python3 -B /private/scripts/deployment_launch.py --role client --"/></launch>'
        result=ET.fromstring(preserve_model_mask(original,dict(gazebo=[2,3],other=[0,1])))
        self.assertEqual(result.find('node').get('launch-prefix'),
                         'taskset -c 0,1,2,3 /usr/bin/python3 -B /private/scripts/deployment_launch.py --role client --')

    def test_published_sim_deadline_uses_the_clock_that_arms_the_physical_window(self):
        src=(W/"scripts/wait_for_phase_d_goal.py").read_text()
        line="publish_task_window(wall_start, args.timeout_s, now_ros_ns, args.arm_token)"
        if line not in src:src+="\n"+line+"\n"
        updated=patch_watcher(src)
        self.assertIn('round11_task_clock.arm_ros_ns if round11_task_clock.mode=="sim" else now_ros_ns',updated)
