#!/usr/bin/python3
"""Separate D measurement only: sample interrupted PCs on per-thread CPU timers."""
import os,sys
from pathlib import Path


def main():
    if os.getenv('CARE_GAZEBO_PROFILE_SETUP_DONE')!='true':
        os.environ['CARE_GAZEBO_PROFILE_SETUP_DONE']='true'
        command=('task_profile_master="${GAZEBO_MASTER_URI:-}"; task_profile_db="${GAZEBO_MODEL_DATABASE_URI:-}"; '
                 'source /usr/share/gazebo/setup.sh; '
                 'export GAZEBO_MASTER_URI="$task_profile_master" GAZEBO_MODEL_DATABASE_URI="$task_profile_db"; exec "$@"')
        os.execv('/bin/bash',['/bin/bash','-c',command,'round17_gazebo_setup','/usr/bin/python3',str(Path(__file__).resolve()),*sys.argv[1:]])
    arguments=list(sys.argv[1:]);ros=[a for a in arguments if a.startswith('__') and ':=' in a];arguments=[a for a in arguments if a not in ros]
    for plugin in ('libgazebo_ros_paths_plugin.so','libgazebo_ros_api_plugin.so'):
        if not any(plugin in a for a in arguments):arguments.extend(['-s','/opt/ros/noetic/lib/'+plugin])
    arguments.extend(ros)
    if os.getenv('CARE_GAZEBO_STACK_PROFILE')=='true':
        root=Path(os.environ['CARE_ROUND17_ROOT']);out=Path(os.environ['CARE_GAZEBO_STACK_DIRECTORY']);out.mkdir(parents=True,exist_ok=True)
        os.environ.update(CARE_DIAG_CPU_PROFILE='true',CARE_DIAG_CPU_PROFILE_OUT=str(out),
            CARE_DIAG_CPU_PROFILE_ARM=str(Path(os.environ['OUT'])/'committed_trajectory.csv'))
        library=os.environ.get('CARE_GAZEBO_CPU_PROFILE_LIB',str(root/'.runtime_tmp/c627_build/cpu_profile/sampler_v2.so'))
        os.environ['LD_PRELOAD']=library+(':'+os.environ['LD_PRELOAD'] if os.environ.get('LD_PRELOAD') else '')
    os.execv('/usr/bin/gzserver',['gzserver',*arguments])

if __name__=='__main__':main()
