"""Separate repeated accepted FREE writes from observed new FREE grid states."""
import numpy as np
from round25_common import *

def run():
    source=OUT/'AW/results.json';data=json.loads(source.read_text())
    for row in data['rows']:
        folder=R24/'windows'/row['tag'];result=json.loads((folder/'result.json').read_text());lo=result['clock']['arm_clock_ns'];hi=result['clock']['cutoff_ros_ns']
        phy=np.memmap(folder/'physics.bin',dtype=[('ns','<i8'),('state','<f8',(28,)),('contacts','<u4')],mode='r');keep=(phy['ns']>=lo)&(phy['ns']<=hi)
        times=phy['ns'][keep].copy();wait=np.max(abs(phy['state'][keep,7:14]),axis=1)<=.01
        file=R24/'CF'/row['tag']/'bag_inputs.npz'
        with np.load(file)as z:stamps=z['grid_stamp_ns'].copy();grids=z['grids'].copy()
        order=np.argsort(stamps,kind='stable');stamps=stamps[order];grids=grids[order]
        at=np.searchsorted(times,stamps,side='right')-1;valid=(stamps>=lo)&(stamps<=hi)&(at>=0);valid&=wait[at.clip(0,len(wait)-1)]
        transitions=0;cells=set();events=[]
        for i in np.flatnonzero(valid):
            if i==0:continue
            changed=np.flatnonzero((grids[i-1]==0)&(grids[i]==1));transitions+=len(changed);cells.update(changed.tolist())
            if len(changed):events.append(dict(publication_ns=int(stamps[i]),previous_publication_ns=int(stamps[i-1]),cells=changed.tolist()))
        row['observed_UNKNOWN_to_FREE_transitions_during_wait']=transitions;row['distinct_observed_new_FREE_cells_during_wait']=len(cells)
        row['grid_transition_events']=events;row['grid_transition_input_sha256']=sha(file)
        row['grid_transition_scope']='Transitions between actual published native grids, counted at publication time while waiting. Changes and aging between publications are interval censored; no claim of every intermediate callback or direct causal attribution.'
        del phy,grids
        print('AW new FREE',row['tag'],transitions,len(cells),flush=True)
    data['initial_analysis_sha256']=sha(source);save(OUT/'AW/results_with_grid_transitions.json',data)

if __name__=='__main__':
    with allocation('Round25 AV-N native UNKNOWN-to-FREE transitions'):run()
