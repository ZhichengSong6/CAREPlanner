"""Additional TB2-S audit of actual retained committed trajectories.

Legacy records do not support a full callback replay. Ambiguous recorded
candidate/query identities are evaluated as explicit alternatives, never chosen
by nearest time. Old F0/XG maps use the requested publication conventions.
"""
import importlib.util,json,sys,csv,re
import numpy as np
from round24_common import *
sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round23'))
from cf_tb1 import NEW,XG,WINDOWS
from tb2_forecast import Forecast


def run(tags,retention_replay=False):
    spec=importlib.util.spec_from_file_location('_tb2_S_causal_reader',WORKTREE/'experiments/viscdf_round23/cf_tb1.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    def only_new(path,value):save(OUT/'CF_S/native_evidence'/Path(path).relative_to(R23/'CF'),value)
    reader.save=only_new
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'),str(ROOT/'.worktrees/online-planner-612/scripts')])
    delta=int(json.loads((OUT/'CF_M/delay_bound.json').read_text())['delta_ns']);model=Forecast('S')
    from a1_oracle import Oracle
    oracle=Oracle()
    for tag in tags:
        destination=OUT/'CF_S'/tag/('result_retention.json' if retention_replay else 'result_v3.json')
        if destination.exists():
            cached=json.loads(destination.read_text())
            if cached.get('complete') and cached.get('e_S_sha256')==model.parameter_sha256:continue
        inputfile=OUT/'retention_staging'/tag/'decoded_cf_inputs.npz' if retention_replay else R23/'CF'/tag/'bag_inputs.npz'
        with np.load(inputfile) as z:
            grids=z['grids'].copy();stamps=z['grid_stamp_ns'].copy();joint=z['joint'].copy()
        folder,start,end,target,clock=reader.context(tag)
        source=OUT/'retention_staging'/tag/'commits.json';commits=json.loads(source.read_text());rows=[]
        used=reader.NewInputs(tag,folder,grids,stamps) if tag in NEW else None
        protocol={}
        if used is not None:
            raw=Path(json.loads((folder/'result.json').read_text())['raw_run_directory'])
            protocol_file=raw/'candidate_vbc_protocol_status.csv'
            with protocol_file.open() as f:
                for row in csv.DictReader(f):
                    text=','.join([row.get('field.data','')]+row.get(None,[]))
                    value=dict(re.findall(r'(?:^|\s)([A-Za-z_0-9]+)=([^\s]+)',text))
                    if value.get('state')!='validated':continue
                    protocol.setdefault(int(value['request_sequence']),[]).append(dict(
                        candidate=int(value['trajectory_stamp_ns']),receipt=int(row['%time']),
                        request_session=value['request_session'],request_sequence=int(value['request_sequence'])))

        for number,commit in enumerate(commits):
            t=commit['receipt_ns']
            if not start<=t<=end:continue
            identity=commit['stamp_ns'];maps=[]
            if used is not None:
                links=protocol.get(commit['sequence'],[])
                candidates={r['candidate'] for r in links}
                matches=[r for r in used.uses if r['receipt']['candidate_stamp_ns'] in candidates and int(r['receipt']['received_sim_ns'])<=t]
                for r in matches:
                    # UNKNOWN is evaluated at the observed commit time, not a later refresh.
                    maps.append((r['snapshot_key'],reader.native_state(used.payload(r['snapshot_sha256']),int(r['receipt']['query_sim_ns']))))
                binding='Exact committed.header.seq -> validated business request_sequence -> candidate identity; all preceding query alternatives, evaluated at their query time'
            else:binding='Two requested legacy publication-time conventions'
            if not maps:
                binding+='; no exact legacy query binding, report publication-time alternatives'
                for lag in (0,delta):
                    at=np.searchsorted(stamps,t-lag,side='right')-1
                    if at<0:raise RuntimeError('Missing preceding commit map '+tag)
                    maps.append(('published:'+str(int(stamps[at])),grids[at]))
            unique={k:s for k,s in maps};maps=list(unique.items())
            byname={name:i for i,name in enumerate(commit['joint_names'])};order=[byname[j] for j in JOINTS]
            relative=np.array([p['time_ns'] for p in commit['points']],np.int64)
            q=np.asarray([[p['q'][j] for j in order] for p in commit['points']],float)
            v=np.asarray([[p['v'][j] for j in order] for p in commit['points']],float)
            assessments=[]
            for key,states in maps:
                assessment=model.audit(relative,q,v,states,now=t)
                assessment['map_key']=key;assessments.append(assessment)
            state=joint[max(0,np.searchsorted(joint[:,0],t,side='right')-1)]
            ee=oracle.transforms(state[1:8][None])['EE_link'][0,:3,3]
            rows.append(dict(ordinal=number,commit_stamp_ns=identity,commit_receipt_ns=t,
                serialized_sha256=commit['serialized_sha256'],map_binding=binding,
                target_distance_m=float(np.linalg.norm(ee-target)),alternatives=assessments,
                rejected_certain=all(not a['safe'] for a in assessments),rejected_possible=any(not a['safe'] for a in assessments)))
            if len(rows)%20==0:print('CF_S',tag,len(rows),'commits',flush=True)
        if not rows:raise RuntimeError('No recorded commits before arrival '+tag)
        n=len(rows);summary=dict(tag=tag,complete=True,qualified_model=False,e_S_sha256=model.parameter_sha256,
            commit_source=str(source),commit_source_sha256=sha(source),committed_trajectories=n,
            rejection_fraction_interval=[sum(r['rejected_certain'] for r in rows)/n,sum(r['rejected_possible'] for r in rows)/n],
            ambiguous_map_commits=sum(len(r['alternatives'])>1 for r in rows),
            publication_fallback_commits=sum('publication-time alternatives' in r['map_binding'] for r in rows),
            rows=rows,scope='TB2-S diagnostic only, whole submitted reference plus all10ms stop-origin intervals. Native20mm VBC/10mm GCDF remain independent. Legacy callback/order ambiguity is explicit, not a unique DR claim.')
        save(destination,summary);print('CF_S completed',tag,n,summary['rejection_fraction_interval'],flush=True)
    save(OUT/'CF_S'/('retention_index.json' if retention_replay else 'index.json'),dict(tags=tags,e_S_sha256=model.parameter_sha256,diagnostic_only=True))

if __name__=='__main__':
    retained='--retention-replay' in sys.argv
    tags=[s for s in sys.argv[1:] if s!='--retention-replay']
    with allocation('TB2 CF_S actual commit audit offline'):run(tags or (NEW if retained else WINDOWS+XG+NEW),retention_replay=retained)
