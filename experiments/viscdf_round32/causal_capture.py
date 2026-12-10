"""Preserve actual joint/issued-command and grid inputs before bag retirement."""
import numpy as np
from runtime_common import *

def run(tag):
    folder=OUT/'windows'/tag;result=json.loads((folder/'result.json').read_text())
    target=OUT/'CF'/tag;target.mkdir(parents=True,exist_ok=True)
    if(target/'input_identity.json').exists():return
    bag=Path(result['raw_run_directory'])/'geometry_observations.bag'
    if not bag.exists():raise RuntimeError('Capture causal inputs before duplicate bag removal')
    import rosbag
    from window_score import native_grids
    grids=native_grids(bag);commands=[];joint=[]
    with rosbag.Bag(str(bag))as stream:
        for topic,msg,t in stream.read_messages(topics=['/care_arm/arm_group_velocity_controller/command_stamped','/care_arm/joint_states']):
            order=[msg.name.index(j)for j in JOINTS];v=[msg.velocity[j]for j in order]
            if topic.endswith('command_stamped'):commands.append([msg.header.stamp.to_nsec(),*v])
            else:joint.append([msg.header.stamp.to_nsec(),*[msg.position[j]for j in order],*v])
    np.savez_compressed(target/'bag_inputs.npz',joint=np.asarray(joint,float),commands=np.asarray(commands,float),
        grids=np.stack([g[2]for g in grids]),grid_stamp_ns=np.asarray([g[0]for g in grids],np.int64))
    save(target/'input_identity.json',dict(bag_sha256=sha(bag),bag=str(bag),parameter_selected=False,
        CF_M_available=False,CF_M_reason='No_TB3_method_selected',array_sha256=sha(target/'bag_inputs.npz'),
        exact_stamps_note='NPZ legacy reader arrays; exact ROS serialized nanosecond stamps also preserved in causal_messages.zlib by retention preparation.',
        private_consumed_map_records=str(folder/'map_use_audit'),floating_map_prefix=str(folder/'float_map'),
        native_UNKNOWN_timeline_preserved=True))

if __name__=='__main__':
    import sys
    run(sys.argv[1])
