#!/usr/bin/env python3
"""Check the real frozen/current-map evidence graph before diagnostic goal arm."""
import json,os,time,xmlrpc.client
from pathlib import Path


def wiring_ready(publishers,subscribers,mapper_topic):
    links=[('/care_planner/perception/tof_ray_observations',None,'/sensor_only_map_gate'),
           ('/care_planner/perception/task_tof_ray_observations','/sensor_only_map_gate','/valid_interval_ray_adapter'),
           ('/care_planner/perception/valid_interval_tof_rays','/valid_interval_ray_adapter','/confidence_map_node')]
    return mapper_topic==links[-1][0] and all(
        (producer is None or producer in publishers.get(topic,())) and consumer in subscribers.get(topic,())
        for topic,producer,consumer in links)


def await_cross_perception():
    import rospy
    master=xmlrpc.client.ServerProxy(os.environ['ROS_MASTER_URI'])
    until=time.monotonic()+15.
    while True:
        state=master.getSystemState('/round13_cross_ready')[2]
        publishers,subscribers=(dict(state[i]) for i in (0,1))
        topic=rospy.get_param('/confidence_map_node/confidence_map/ray_observation_topic','')
        ready=wiring_ready(publishers,subscribers,topic)
        report=dict(ready=ready,mapper_topic=topic,publishers=publishers,subscribers=subscribers)
        if ready or time.monotonic()>=until:
            directory=Path(os.environ['CARE_WINDOW_CLOCK_DIRECTORY']);directory.mkdir(parents=True,exist_ok=True)
            (directory/'cross_perception_wiring.json').write_text(json.dumps(report,indent=2)+'\n')
            if ready:return
            raise RuntimeError('Frozen/current-map evidence graph is not the registered diagnostic graph')
        time.sleep(.05)
