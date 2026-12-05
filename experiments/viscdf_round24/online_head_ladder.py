"""Actual previous-round S0/S4 query false negatives, accepted A1' ladder."""
import json,math,sys
from collections import Counter
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
from cf_tb1 import NEW

def run():
    from a1_oracle import Oracle
    from online_viscdf_audit import scene_labels
    oracle=Oracle();totals={h:Counter() for h in (1,5)};causes={h:Counter() for h in (1,5)};groups={h:Counter() for h in (1,5)};sources=[]
    for tag in NEW:
        root=R23/'windows'/tag;result=json.loads((root/'result.json').read_text());lo=result['clock']['arm_clock_ns'];hi=lo+60_000_000_000
        world=json.loads((root/'world_observer.json').read_text())['source_world']
        for file in sorted((root/'viscdf_audit').glob('queries_*.jsonl')):
            sources.append(dict(file=str(file),sha256=sha(file)))
            for line in file.open():
                row=json.loads(line)
                if row.get('ros_ns')is None or not lo<=row['ros_ns']<=hi or row.get('role')=='selected_pose_measurement':continue
                heads=row['head_ids'];wanted=[h for h in (1,5) if h in heads]
                if not wanted:continue
                x=np.asarray(row['inputs_p_then_q']);y=np.asarray(row['outputs']).reshape(len(x),len(heads))
                for start in range(0,len(x),512):
                    a=x[start:start+512];labels=scene_labels(oracle,a[:,3:],a[:,:3],world);frames,_=oracle.frames(a[:,3:])
                    local=np.einsum('nsji,nsj->nsi',frames[:,:,:3,:3],a[:,:3,None].transpose(0,2,1)-frames[:,:,:3,3])
                    xx,yy,z=np.moveaxis(local,-1,0);d=(abs(xx)<=z*math.tan(math.radians(25)))&(abs(yy)<=z*math.tan(math.radians(33)))&(z>=.02)&(z<=.75)
                    levels=[labels['O1'],d,labels['frustum'],labels['O2'],labels['O3']]
                    for h in wanted:
                        j=h-1;pred=y[start:start+len(a),heads.index(h)]>=0;truth=levels[-1][:,j];fn=~pred&truth
                        totals[h].update(n=len(a),tp=int((pred&truth).sum()),fn=int(fn.sum()))
                        for k in np.flatnonzero(fn):
                            changed=[levels[t][k,j]!=levels[t+1][k,j] for t in range(4)]
                            if pred[k]!=levels[0][k,j]:reason='learning'
                            elif sum(changed)>1:reason='multiple_steps'
                            elif any(changed):reason=['depth','FOV_shape','self_occlusion','scene_occlusion'][changed.index(True)]
                            else:reason='numerical_residual'
                            causes[h][reason]+=1
                            dep=float(z[k,j]);edge=float(labels['edge_deg'][k,j]);groups[h]['depth:'+('<.2' if dep<.2 else '.2-.7' if dep<=.7 else '>.7')]+=1
                            groups[h]['edge:'+('<5' if edge<5 else '5-15' if edge<=15 else '>15')]+=1
                            groups[h]['self_occluded:'+str(bool(labels['self_blocked'][k,j]))]+=1
        print('Online head ladder',tag,flush=True)
    rows=[]
    for h in (1,5):
        d=dict(totals[h]);d.update(head='S'+str(h-1),recall=d['tp']/(d['tp']+d['fn']) if d['tp']+d['fn'] else None,missed_visible_causes=dict(causes[h]),false_negative_groups=dict(groups[h]));rows.append(d)
    save(OUT/'VA/S0_S4_ladder.json',dict(rows=rows,sources=sources,classification='Accepted A1 prime order: learning; multiple changed steps; single changed ladder step. Actual online query occurrences retained, not a random resampling.',model_changed=False))

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    with allocation('VisCDF online head ladder offline'):run()
