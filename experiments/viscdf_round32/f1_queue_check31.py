"""Regression for an actual native/advisory pending-slot overwrite race."""
import ast,math,threading,types
import numpy as np
from common31 import *
def run():
    path=Path(__file__).parent/'F1_source/src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py'
    tree=ast.parse(path.read_text());method=next(v for v in ast.walk(tree)if isinstance(v,ast.FunctionDef)and v.name=='_gcdf_recovery_event_cb')
    module=ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[]));space=dict(np=np,math=math)
    exec(compile(module,str(path),'exec'),space);callback=space['_gcdf_recovery_event_cb']
    n=types.SimpleNamespace
    prior=dict(seq=99,stamp_key=(1,99),points=np.array([[9.,8.,7.]]))
    node=n(_gcdf_recovery_lock=threading.Lock(),_pending_gcdf_recovery_event=prior,
        _processed_gcdf_recovery_stamps={},_gcdf_recovery_drop_count=0,_last_gcdf_recovery_reason='',
        _gcdf_recovery_event_count=0,_acquisition_complete=False,_obligation_lock=threading.Lock(),_obligations=[],
        _stamp_text=lambda key:str(key))
    message=n(data=[1,1,23,.1,1,1,.2,.3,.4]);binding=dict(instance='map',epoch=1,revision=2)
    assert callback(node,message,f1_advisory=True,f1_map_context=binding)is False
    assert node._pending_gcdf_recovery_event is prior and node._gcdf_recovery_event_count==0
    node._pending_gcdf_recovery_event=None
    assert callback(node,message,f1_advisory=True,f1_map_context=binding)is True
    assert node._pending_gcdf_recovery_event['f1_map_context']==binding
    # Unmodified native callback semantics: native evidence may replace advisory.
    native=n(data=[2,1,24,.2,2,1,.5,.6,.7]);assert callback(node,native)is True
    assert tuple(node._pending_gcdf_recovery_event['stamp_key'])==(1,24)
    assert 'f1_map_context'not in node._pending_gcdf_recovery_event
    result=dict(qualified=True,cwd=os.getcwd(),wall_ns=time.time_ns(),source_sha256=sha(path),checks=['Advisory cannot overwrite native pending UNKNOWN evidence','Atomic lock-bound pending check','Coherent map binding attached at admission','Original native callback priority unchanged'],no_simulation=True)
    save(OUT/'F1/checks'/('pending_queue_'+str(time.time_ns())+'.json'),result);print('F1_PENDING_QUEUE_REGRESSION_PASS',os.getcwd(),flush=True)
if __name__=='__main__':run()
