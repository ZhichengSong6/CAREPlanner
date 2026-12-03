"""Select the required raw task streams without recording duplicate depth rays.
No robot, planner, audit, timer, subscriber or publisher is changed.
"""
def minimal(script,enabled=False):
 if not enabled:return script
 lines=script.splitlines(keepends=True);matches=[i for i,s in enumerate(lines) if ' rosbag record ' in s and 'geometry_observations.bag' in s]
 if len(matches)!=1:raise ValueError('Expected exactly one passive geometry recorder')
 i=matches[0]
 for topic in ('/care_planner/perception/valid_interval_tof_rays','/care_planner/perception/task_tof_ray_observations'):
  lines[i]=lines[i].replace(' '+topic+' ',' ')
 for topic in ('/clock','/care_arm/joint_states','/care_planner/optimized_trajectory','/care_planner/committed_trajectory','/care_planner/confidence_map/tracking_evidence','/care_planner/confidence_map/tracking_strict_shadow','/rosout_agg'):
  if topic not in lines[i].split():raise ValueError('Required task raw stream missing '+topic)
 return ''.join(lines)
