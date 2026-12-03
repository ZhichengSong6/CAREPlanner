"""Causal map/state counterfactuals for LV4 rejection transactions, offline only."""
import argparse,csv,io,json,os,re,shlex,subprocess
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round21_protocol import stage,W
from run_round8_regression import load,save,digest
from round21_xa import states as joint_states
from round18_s0 import current_table
from round20_impact import at
from audit_mount_envelope import replay
from compute_fixed_mount_mask import RobotGeometry,distance

def curves(z,name):
 result={}
 with z.open('run/'+name+'.csv') as f:
  for r in csv.DictReader(io.TextIOWrapper(f)):
   if not r.get('field.header.stamp','').isdigit():continue
   points=[];i=0
   while r.get('field.points'+str(i)+'.positions0') not in (None,''):
    p='field.points'+str(i)+'.';points.append(dict(t=int(r[p+'time_from_start'])/1e9,q=[float(r[p+'positions'+str(j)]) for j in range(7)],v=[float(r[p+'velocities'+str(j)]) for j in range(7)]));i+=1
   result[int(r['field.header.stamp'])]=points
 return result

def build(root):
 out=stage(root)/'lv4/review_alignment/native';out.mkdir(parents=True,exist_ok=True)
 source=Path(__file__).with_name('round21_native_audit.cpp').read_text()
 # This separate offline executable adds the same recorded StartRecovery object
 # as production. It never replaces an experiment binary or its fingerprint.
 source=source.replace('if(result.empty())result=auditUnifiedReference', '''StartRecovery recovery;const StartRecovery* rec=nullptr;
    if(j.get<bool>("start_recovery",false)) {
     Eigen::VectorXd qm(7);int k=0;for(const auto& v:j.get_child("measured_q"))qm[k++]=v.second.get_value<double>();
     std::vector<VbcPrimitiveFrame> frames;if(!geom.computeTrajectory(fk,{qm},&frames,&error))throw std::runtime_error(error);
     recovery.initial=frames[0];recovery.velocity=Eigen::Map<Eigen::VectorXd>(trajectory.points[0].velocities.data(),7);rec=&recovery;
    }
    if(result.empty())result=auditUnifiedReference''')
 source=source.replace('cloud,grid,occupied,schedule,w);','cloud,grid,occupied,schedule,w,rec);')
 cpp=out/'audit.cpp';cpp.write_text(source);obj=out/'audit.o';binary=out/'audit'
 recipe=root/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/build/care_confidence_map/CMakeFiles/trajectory_vbc_selector_temporal_cluster_node.dir'
 variables=dict(l.split(' = ',1) for l in (recipe/'flags.make').read_text().splitlines() if ' = ' in l);flags=[]
 for k in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS'):flags+=shlex.split(variables[k].replace('r1_unknown_task_continuation_','r1_unknown_task_lookahead_'))
 subprocess.run(['/usr/bin/c++','-I'+str(W/'src/care_confidence_map/include'),'-I'+str(W/'src/egocentric_arm_planner/include'),*flags,'-O2','-c',str(cpp),'-o',str(obj)],check=True)
 link=shlex.split((recipe/'link.txt').read_text().replace('r1_unknown_task_continuation_','r1_unknown_task_lookahead_'));link=[x for x in link if not x.endswith('.cpp.o')];link[link.index('-o')+1]=str(binary);link.insert(1,str(obj));subprocess.run([*link,'-lcrypto'],cwd=recipe.parents[1],check=True)
 save(out/'identity.json',dict(sha256=digest(binary),source_sha256=digest(cpp),offline_only=True,online_artifacts_unchanged=True));return binary

def run(root,tag):
 out=stage(root);dest=out/'lv4/review_alignment';dest.mkdir(parents=True,exist_ok=True);binary=build(root)
 ta=load(out/'ta'/(tag+'.json'));joint=joint_states(out/'retained'/tag/'native_original.zip')
 with ZipFile(out/'retained'/tag/'native_original.zip') as z:raw=curves(z,'raw_candidate_trajectory');audited=curves(z,'audited_candidate_trajectory')
 with np.load(out/'cache'/(tag+'_grids.npz')) as z:maps={k:z[k].copy() for k in z.files}
 # A plan's immutable speed-row receipt is the actual solver-map identity.
 planmap={}
 for line in (out/'retained'/tag/'native_events.jsonl').open():
  e=json.loads(line)
  if '[LV3_SPEED_ROW]' not in e['text']:continue
  f=dict(re.findall(r'(\w+)=([^\s]+)',e['text']));planmap[int(f['plan'])]=(int(f['map_ns']),int(f['map_version']))
 oldpath,table=current_table(root);geom=RobotGeometry(W/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');env=dict(os.environ,CARE_DIAGNOSTIC_RUN='true',CARE_START_RECOVERY='true',CARE_TRACKING_ENVELOPE_FILE=str(root/'.runtime_tmp'/tag/'baseline/fixed/runtime/tracking_envelope.json'))
 proc=subprocess.Popen([str(binary),str(W/'src/arm_description/urdf/Arm.urdf'),str(W/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'),str(oldpath)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
 grid=dest/'input_grid.u8';results=[]
 def call(knots,mi,q,v):
  maps['states'][mi].astype('u1').tofile(grid);packet=dict(grid=str(grid),knots=knots,measured_check=True,measured_q=q,measured_v=v,start_recovery=True)
  proc.stdin.write(json.dumps(packet)+'\n');proc.stdin.flush();s=proc.stdout.readline()
  if not s:raise RuntimeError('Offline native auditor exited')
  return json.loads(s)
 for c in ta['cycles']:
  terminal=c.get('timeline',{}).get('admission_terminal')
  if not terminal:continue
  f=terminal['fields']
  if f.get('committed')=='1':continue
  gate=f.get('safety_gate');row=dict(plan=c['plan'],at_ns=terminal['at_ns'],gate=gate,reason=f.get('reason'),category=None,evidence=[])
  if gate is None:
   row.update(audit_rejection=False,disposition=f.get('result'),evidence=['Transport cancellation/expiration without a failed audit gate is excluded from e review counts.'])
  else:
   row['audit_rejection']=True
   if gate in ('state_evidence','start_continuity'):
    row.update(category='state_time_difference',evidence=[f.get('failure_subcondition'),f.get('reason')],timestamp_inputs={k:v for k,v in f.items() if any(s in k for s in ('state_check','joint_stamp','grid_stamp','age_ms','measured_stamp'))})
   elif gate=='monitor_infeasible' or gate=='vbc' and f.get('unified_check')=='tracking_clearance':
    ident=(int(f.get('map_stamp_ns',0)),int(f.get('map_version',0)));ix=np.flatnonzero((maps['stamps']==ident[0])&(maps['source_versions']==ident[1]));jm=int(f.get('native_joint_stamp_ns',0));knots=audited.get(int(f.get('audited_trajectory_stamp_ns',0)));pm=planmap.get(c['plan']);px=np.flatnonzero((maps['stamps']==pm[0])&(maps['source_versions']==pm[1])) if pm else []
    if len(ix)==1 and jm in joint and knots:
     q,v=joint[jm];actual=call(knots,int(ix[0]),q,v);row['actual_native_replay']=actual
     if len(px)==1:
      previous=call(knots,int(px[0]),q,v);row['same_curve_and_state_on_planning_map']=previous;row['planning_map']=pm;row['audit_map']=ident
      if previous['pass'] and not actual['pass']:row.update(category='map_changed',evidence=['Same executable and measured state pass on planning map, fail on actual audit map.'])
     original=raw.get(int(f.get('raw_candidate_stamp_ns',0)))
     if row['category'] is None and original:
      # Remove only the recorded continuity translation. Keep executable tail,
      # velocities, map, measured stop gate and all physical audits identical.
      delta=np.asarray(knots[0]['q'])-np.asarray(original[0]['q']);unshift=[dict(p,q=(np.asarray(p['q'])-delta).tolist()) for p in knots]
      previous=call(unshift,int(ix[0]),q,v);row['same_map_unshifted_executable']=previous;row['continuity_translation_inf_rad']=float(np.max(abs(delta)))
      if previous['pass'] and not actual['pass']:row.update(category='state_time_difference',evidence=['Measured-state continuity translation alone changes passing executable into rejected executable.'])
     if row['category'] is None and actual['cell']>=0 and actual['link'] in table['links']:
      # Re-evaluate the *same* executed curve and blocker using endpoint/nodal
      # distances and velocities. A passing nodal row with a failing interval
      # enclosure is a concrete model difference, not merely different versions.
      link=actual['link'];phase=actual['phase_s'];ts=np.array([p['t'] for p in knots]);k=int(np.clip(np.searchsorted(ts,phase,'right')-1,0,len(ts)-2));endpoints=[]
      for j in (k,k+1):
       qq=np.array(knots[j]['q']);pose=geom.poses([link],qq[None])[link][0];dd=[]
       for solid in geom.geometry_by_link[link]:
        trans=pose@solid['origin'];local=(replay.COORDS[actual['cell']]-trans[:3,3])@trans[:3,:3];dd.append(float(distance(solid,local[None])[0]))
       speed=float(abs(np.array(knots[j]['v']))@np.array(table['links'][link]['lever_m']));lookup=at(table,link,speed)
       endpoints.append(dict(k=j,t=knots[j]['t'],q=qq.tolist(),v=knots[j]['v'],d_m=min(dd),proxy_mps=speed,r_m=lookup['r_m'],passes=min(dd)>=lookup['r_m']))
      row['same_curve_nodal_rows']=endpoints
      if actual['result']!='measured_frame_check' and all(p['passes'] for p in endpoints):row.update(category='model_difference',evidence=['Exact same curve, map, link and blocker pass both endpoint nodal rows but fail production continuous interval enclosure/stop test. Values retained; this does not waive the production check.'])
     if row['category'] is None:row['evidence'].append('Counterfactuals do not isolate the cause; not forced into a same-input model disagreement without proof.')
    else:row['evidence'].append('Exact path/state/map transaction unavailable for this native gate.')
   else:row['evidence'].append('Full VBC/protocol counterfactual not reproduced by a distance-only oracle; left unclassified.')
  results.append(row);save(dest/(tag+'.json'),dict(rows=results))
 proc.stdin.close();proc.wait()
 result=dict(tag=tag,transactions=len(results),audit_rejections=sum(x['audit_rejection'] for x in results),counts=dict(Counter(x['category'] or 'unclassified' for x in results if x['audit_rejection'])),non_audit_transport_outcomes=sum(not x['audit_rejection'] for x in results),rows=results,complete=all(x['category'] is not None for x in results if x['audit_rejection']))
 save(dest/(tag+'.json'),result);print({k:v for k,v in result.items() if k!='rows'},flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tag');a=p.parse_args();run(a.root,a.tag)
