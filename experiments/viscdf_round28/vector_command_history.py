"""Conservative vectorized publication-interval checks for passive supervision.

Every newly arrived record is checked before pruning. Retain the original2s
history for overlapping publications; persist the earliest negative boundary.
This is not a command producer, brake model, or replacement native monitor.
"""
import numpy as np

class CommandHistory:
    def __init__(self,dtype):
        self.dtype=dtype;self.recent=np.empty(0,dtype);self.negative=None

    def update(self,incoming,cutoff):
        incoming=np.asarray(incoming,dtype=self.dtype)
        rows=np.concatenate((self.recent,incoming))if len(incoming)else self.recent
        neg=rows[(rows['stage']==9)&(rows['kind']==4)]
        if len(neg):
            row=neg[int(np.argmin(neg['begin']))]
            if self.negative is None or int(row['begin'])<self.negative['mono']:
                self.negative=dict(mono=int(row['begin']),sim=int(row['sim']))
        events=[]
        if self.negative is not None:
            after=rows[rows['end']>=self.negative['mono']]
            original=after[(after['stage']==2)&(after['kind']==1)]
            if len(original):
                row=original[int(np.argmin(original['begin']))]
                events.append(dict(reason='original_output_after_predicted_h',event=self.negative['sim'],
                    extra=dict(stage=2,output_begin_mono_ns=int(row['begin']),decision_mono_ns=self.negative['mono'])))
            unknown=after[np.isin(after['stage'],(3,4,6,7))&(after['kind']==8)&np.any(after['v']!=0,axis=1)]
            if len(unknown):
                row=unknown[int(np.argmin(unknown['begin']))]
                events.append(dict(reason='forwarded_source_unresolved_after_negative',event=self.negative['sim'],
                    extra=dict(stage=int(row['stage']),diagnostic_abort=True)))
        self.recent=rows[rows['end']>=cutoff].copy()
        return self.negative,events

