"""Actual-window stop replay and exact-version seven-class diagnostics."""
import argparse,copy
from pathlib import Path
from round20_protocol import stage
from run_round8_regression import load,save

def run(root,tags):
 import round19_monitor_classes as exact
 exact.R=root;exact.O=stage(root);exact.inputs.cache_clear()
 import replay_floor_stops as sweeps
 from score_start_motion import score as starts
 original_read=sweeps.read
 for tag in tags:
  out=stage(root);mf=next(out.glob('*/metrics/'+tag+'/metrics.json'));m=load(mf);lo=m['clock']['arm_clock_ns'];hi=lo+round(m['clock']['target_sim_duration_s']*1e9)
  if m.get('S5_native_stop_replay') is None:
   starts(root,tag,mf.parent,interval_ns=(lo,hi));record=root/'.runtime_tmp'/tag/'baseline/runs'/(tag+'.json')
   def read(path):
    value=original_read(path)
    if Path(path)==record:
     value=copy.deepcopy(value);value['result']['benchmark_window'].update(start_ros_ns=lo,end_ros_ns=hi)
    return value
   sweeps.read=read
   try:stop=sweeps.score(root,mf.parent,tag)
   finally:sweeps.read=original_read
   m['S5_native_stop_replay']=stop;save(mf,m)
 # Reuse the independently bounded full-stop/reference calculation, replacing
 # only temporal-map lookup with the actual reader's signed version receipt.
 p=Path(__file__).with_name('round15_monitor_diagnostics.py');s=p.read_text()
 s=s.replace('hi=lo+60_000_000_000','hi=lo+round(m["clock"]["target_sim_duration_s"]*1e9)')
 s=s.replace("j=int(np.searchsorted(ts,n.get('grid_stamp_ns',when),side='right')-1)","j=monitor_index(tag,n,maps)")
 s=s.replace("k=int(np.searchsorted(ts,sign_map_ns if sign_map_ns else owner,side='right')-1)","k=signing_index(tag,owner,maps)")
 s=s.replace("elif nominal and nominal['lower_m']>=.005 and post is not None and post>=.005 and continued is not None and event.get('end_reason')=='settled':", "elif nominal and nominal['lower_m']>=.005 and post is not None and post>=.005 and continued is not None and continued['lower_m']>=.005 and event.get('end_reason')=='settled':")
 s=s.replace("else:category=7;reason=n['reason']", "else:category=7;reason='insufficient_continuation_or_interval_bound:'+n['reason']")
 module=dict(__name__='round20_monitor_analysis',__file__=str(p.resolve()),monitor_index=exact.monitor_index,signing_index=exact.signing_index)
 exec(compile(s,str(p),'exec'),module);module['analyze'](root,round_numbers=(20,),output_round=20,selected_tags=tags)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args();run(a.workspace,a.tags)
