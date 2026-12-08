"""Registered EtP decision kernel; native-chain adapter is a separate gate.

This module never publishes commands. The adapter must provide the real F0
goal/exploration signoff callbacks and original filter/O3 gain evaluation.
No model or gradient is imported; no formal EtP run is enabled here.
"""
import math,time
import numpy as np

class EtPPolicy:
    def __init__(self,limits,seed=2026112620):
        self.limits=np.asarray(limits,float)
        if self.limits.shape!=(7,2)or not np.isfinite(self.limits).all()or np.any(self.limits[:,1]<=self.limits[:,0]):
            raise ValueError('Seven original finite joint limits required')
        if seed!=2026112620:raise ValueError('EtP seed is preregistered')
        self.rng=np.random.RandomState(seed);self.active=None;self.sequence=0;self.audit_event=None;self.check_cancel=None

    @staticmethod
    def signed(receipt):
        if not isinstance(receipt,dict)or type(receipt.get('accepted'))is not bool:
            raise ValueError('Explicit native signoff outcome required')
        if receipt['accepted']and(not receipt.get('signoff_identity')or receipt.get('motion_authorized')is not True):
            raise ValueError('A preview/geometric proposal cannot authorize EtP motion')
        return receipt['accepted']

    def decide(self,q_now,now_sim_s,map_identity,goal_signoff,native_filter,O3_gain,exploration_signoff,arrived):
        started=time.perf_counter_ns();q=np.asarray(q_now,float).reshape(7)
        if not np.isfinite(q).all():raise ValueError('Measured decision pose must be finite')
        self.sequence+=1
        log=dict(sequence=self.sequence,sim_s=float(now_sim_s()),q=q.tolist(),map_identity=map_identity,
            VisCDF_selection_queries=0,VisCDF_guidance_queries=0,candidate_batches=[],route_attempts=[])
        def emit(kind,**fields):
            if self.audit_event is not None:
                self.audit_event(dict(sequence=self.sequence,kind=kind,sim_s=float(now_sim_s()),
                    elapsed_wall_s=(time.perf_counter_ns()-started)/1e9,**fields))
        emit('decision_started',q=q.tolist(),map_identity=map_identity)
        def done(action,**kw):
            log.update(action=action,wall_s=(time.perf_counter_ns()-started)/1e9,ended_sim_s=float(now_sim_s()),**kw)
            emit('decision_completed',action=action)
            return log
        if self.check_cancel is not None:self.check_cancel()
        # The native callback is authoritative; a preview, local geometric
        # clearance or a predicted visible target cannot substitute for it.
        emit('goal_signoff_started')
        goal=goal_signoff();log['goal_signoff']=goal
        emit('goal_signoff_completed',receipt=goal)
        if self.signed(goal):
            self.active=None;return done('execute_signed_goal')
        if self.active is not None:
            elapsed=float(now_sim_s())-self.active['accepted_sim_s']
            reached=bool(arrived(self.active['q']))
            if elapsed<0:raise ValueError('Simulation time moved backwards')
            if not reached and elapsed<10.:
                return done('continue_signed_exploration',active=self.active)
            log['previous_exploration_end']='arrived'if reached else'timeout10s'
            self.active=None
        candidates=[]
        for size in (32,64):
            batch=[]
            emit('candidate_batch_started',requested=size)
            for index,pose in enumerate(self.rng.uniform(self.limits[:,0],self.limits[:,1],size=(size,7))):
                emit('candidate_started',batch_size=size,index=index,q=pose.tolist())
                filtering=native_filter(pose);accepted=filtering.get('accepted')is True
                gain=O3_gain(pose,map_identity)if accepted else 0
                if isinstance(gain,(bool,np.bool_))or not isinstance(gain,(int,np.integer))or gain<0:
                    raise ValueError('O3 gain must be a nonnegative UNKNOWN-union voxel count')
                distance=float(np.linalg.norm(pose-q));score=int(gain)*math.exp(-.5*distance)
                batch.append(dict(index=index,q=pose.tolist(),filter=filtering,G=int(gain),distance_rad=distance,score=score))
                emit('candidate_completed',batch_size=size,candidate=batch[-1])
                if self.check_cancel is not None:self.check_cancel()
            log['candidate_batches'].append(dict(requested=size,candidates=batch))
            candidates=batch
            if any(c['G']>0 for c in candidates):break
        if not any(c['G']>0 for c in candidates):return done('exploration_exhausted_hold')
        ranked=sorted((c for c in candidates if c['G']>0),key=lambda c:(-c['score'],c['index']))
        for rank,candidate in enumerate(ranked[:4],1):
            emit('exploration_signoff_started',rank=rank,candidate_index=candidate['index'])
            signed=exploration_signoff(candidate)
            emit('exploration_signoff_completed',rank=rank,candidate_index=candidate['index'],receipt=signed)
            log['route_attempts'].append(dict(rank=rank,candidate_index=candidate['index'],signoff=signed))
            if self.signed(signed):
                self.active=dict(q=candidate['q'],accepted_sim_s=float(now_sim_s()),signoff=signed,
                    candidate_index=candidate['index'],G=candidate['G'],score=candidate['score'])
                return done('execute_signed_exploration',active=self.active)
        return done('no_signed_exploration_hold')
