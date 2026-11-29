"""Owned reference and physical states shared by the round-nine envelope experiments."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from brake_start_envelope import geometry,physical_command_times,physics_slice
from brake_start_trials import EDGES,MODEL,STUDY,read
from calibrate_tracking_envelope import sha
from h2_combined_excursion import issued_reference_indexes
from h2_phase_measurement import LINKS,native_stop,signed_reference

W=Path(__file__).resolve().parents[2]


def groups(root,training):
    base=root/STUDY;g1=base/'612_round7/g1';h2=base/'612_round8/h2'
    if training:
        return [g1/'main',g1/'external',g1/'domain_train',g1/'domain_validation',h2/'training',h2/'training_long']
    return [h2/'independent',h2/'independent_long',g1/'domain_validation']


@lru_cache(maxsize=30)
def session_identity(folder):
    provenance=read(folder/'provenance.json');live=read(folder/'live_components.json')
    if provenance['collision_urdf_sha256']!=sha(W/MODEL) or live['controller_loaded_so_sha256']!=provenance['controller_so_sha256']:
        raise ValueError('Different collision model or physical controller: '+str(folder))
    return dict(provenance_sha256=sha(folder/'provenance.json'),controller_sha256=provenance['controller_so_sha256'],
                recorded_world_sha256=provenance['world_sha256'],physical_urdf_sha256=provenance['physics_without_sensors_sha256'])


class Trial:
    def __init__(self,cohort,path):
        self.path=path;self.cohort=cohort;self.record=r=read(path)
        self.session=folder=cohort/'sessions'/r['session'];self.identity=session_identity(folder)
        if self.identity['provenance_sha256']!=r['trace_session_provenance_sha256'] or sha(path.with_suffix('.npz'))!=r['raw_npz_sha256']:
            raise ValueError('Changed signed physical source: '+str(path))
        with np.load(path.with_suffix('.npz')) as z:self.controls={k:z[k] for k in z}
        self.native=n=native_stop(r);self.owner=r['execution_stamp_ns']
        begin,trigger,brake,end=r['begin_ros_ns'],n['trigger_ns'],n['first_brake_ns'],n['settled_ns']
        adj=r if not n['preempted_before_injection'] else dict(r,trigger_ros_ns=trigger,settled_native_ros_ns=end,native_log=[])
        self.times=physical_command_times(adj,self.controls)
        self.phy=phy=physics_slice(folder/'physics.bin',min(begin,trigger-50_000_000),end);self.ns=t=phy['ns']
        if np.any(phy['contacts']):raise ValueError('Calibration contact')
        active_plugin=self.controls['plugin'];from_owner=(active_plugin[:,0]>=begin)&(active_plugin[:,0]<=end)
        if not np.all(active_plugin[from_owner,1]==1):raise ValueError('Physical actuator left tracking')
        self.sq,self.sv=signed_reference(r['reference_knots'],(t-begin)*1e-9)
        issued=self.controls['ref'];has_reference=t>=int(issued[0,0]);valid=t>=begin
        if np.any(valid & ~has_reference):raise ValueError('No reference preceding motion owner')
        left,right=issued_reference_indexes(issued[:,0],t[valid],brake)
        self.prior=np.zeros((len(t),15));self.issued=self.prior.copy()
        self.prior[valid]=issued[left];self.issued[valid]=issued[right]
        joint=self.controls['joint'];j=np.searchsorted(joint[:,0],t,'right')-1
        if np.any(j[valid]<0):raise ValueError('No prior observed joint state for owner')
        self.measured=joint[np.maximum(0,j)];ages=t[valid]-self.measured[valid,0]
        if np.any((ages<0)|(ages>50_000_000)):raise ValueError('Stale observed joint source')
        eligible=[row for row in r['tracker'] if row[1]==self.owner and row[2]=='EXECUTING' and row[4]=='active_trajectory']
        self.first_issue=eligible[0][0] if eligible else brake
        self.active=np.flatnonzero((t>=begin)&(t<brake));self.braking=np.flatnonzero(t>=brake)
        self.before=np.flatnonzero((t>=max(begin,trigger-50_000_000))&(t<=trigger));self.after=self.braking
        self.owned_prior=(self.prior[:,0]>=self.first_issue)&(self.prior[:,0]<brake)
        self.known_joint_header=(self.measured[:,0]>=begin)
        self.observed_sources=np.flatnonzero((t>=trigger-50_000_000)&(t<=trigger)&np.isin(t,joint[:,0].astype(np.int64)))

    def identity_record(self):
        r=self.record
        return dict(cohort=self.cohort.name,index=r['index'],kind=r['kind'],session=r['session'],
                actual_owner_ns=self.owner,begin_ns=r['begin_ros_ns'],actual_stop_ns=self.native['trigger_ns'],
                first_brake_command_ns=self.native['first_brake_ns'],settled_ns=self.native['settled_ns'],
                conditional_source_trial_sha256=sha(self.path),raw_control_sha256=r['raw_npz_sha256'],
                actual_first_executing_ns=self.first_issue,**self.identity)
