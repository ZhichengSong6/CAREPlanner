"""Compare the isolated error adapter with the unchanged TB2 native reader."""
import sys
import numpy as np
from round25_common import *
from cf_methods import Model

def run():
    from tb2_forecast import Forecast
    from cf_history import install
    from types import SimpleNamespace
    from cf_tb1 import ordered_history
    history=install(SimpleNamespace(ordered_history=ordered_history));old=Forecast('M','tb2_online');new=Model('M-A')
    if hasattr(new.lib,'tb1_forecast'):raise RuntimeError('Raw unguarded CF entry was exported')
    table=json.loads((R24/'TB2/e_M.json').read_text());new.model=dict(method='M-A',material_speed_upper_mps=table['speed_upper_mps'],e_m=[table['e_m'][link]for link in LINKS])
    results=[]
    for tag in ('c632f0002e1retry2','c632f0015n1','c629exg014e1'):
        with np.load(R23/'CF'/tag/'bag_inputs.npz')as z:joint=z['joint'].copy();commands=z['commands'].copy();grids=z['grids'].copy();stamps=z['grid_stamp_ns'].copy()
        commands=commands[np.argsort(commands[:,0],kind='stable')];order=np.argsort(stamps,kind='stable');stamps=stamps[order];grids=grids[order]
        for fraction in(.25,.5,.75):
            row=joint[int((len(joint)-1)*fraction)];stamp=int(row[0]);decision=stamp+1_000_000;issued=commands[commands[:,0]<=decision];ht,hv=history(issued[:,0],issued[:,1:],stamp);at=np.searchsorted(stamps,decision,side='right')-1
            a=old.evaluate(row[1:8],row[8:15],stamp,decision,ht,hv,grids[at]);b=new.evaluate(row[1:8],row[8:15],stamp,decision,ht,hv,grids[at]);errors={}
            for key in a:
                av,bv=np.asarray(a[key]),np.asarray(b[key]);errors[key]=float(np.max(abs(av-bv)))if av.size else 0.
            if any(x>1e-12 for x in errors.values()):raise RuntimeError('Original TB2 geometry/prediction differs under the same errors: '+str(errors))
            results.append(dict(tag=tag,state_ns=stamp,maximum_difference=max(errors.values())))
    save(OUT/'TB3/CF/adapter_equivalence.json',dict(qualified=True,diagnostic_only=True,rows=results,old_parameter_sha256=sha(R24/'TB2/e_M.json'),native_binary_sha256=new.binary_sha256,raw_entry_hidden=True,maximum_difference=max(r['maximum_difference']for r in results)))
    print('TB3 diagnostic adapter equivalence9 cases PASS',flush=True)

if __name__=='__main__':
    with allocation('Round25 offline CF adapter equivalence'):run()
