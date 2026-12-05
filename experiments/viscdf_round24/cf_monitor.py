"""TB2-M CF from the retained causal inputs; all writes go to round24.

Uses the identical native physical geometry/predictor ABI with an explicitly
M-role parameter load. Old evidence and old tables are never modified.
"""
import importlib.util,json,sys
from round24_common import *
sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round23'))
from tb2_forecast import Forecast
from cf_tb1 import NEW,XG,WINDOWS

class MonitorForecast(Forecast):
    def __init__(self):super().__init__('M','tb2_online' if os.environ.get('CARE_CF_FINAL_M_READER')=='true' else 'tb2_forecast')
    def evaluate(self,*args):
        result=super().evaluate(*args)
        result['lookahead_contract']='Producer guards proposed constant100Hz frame before release. Frozen21ms consists of next10ms guard period plus maximum11ms measured stop chain. No later nominal frame may pass without a new guard.'
        return result

def main(tags,retention_replay=False):
    final_reader=os.environ.get('CARE_CF_FINAL_M_READER')=='true'
    spec=importlib.util.spec_from_file_location('_tb2_causal_reader',WORKTREE/'experiments/viscdf_round23/cf_tb1.py')
    reader=importlib.util.module_from_spec(spec)
    if retention_replay or final_reader:
        source=(WORKTREE/'experiments/viscdf_round23/cf_tb1.py').read_text()
        if retention_replay:source=source.replace("inputfile=destination/'bag_inputs.npz'", "inputfile=RETENTION_INPUTS/tag/'decoded_cf_inputs.npz'")
        source=source.replace('worst=worst,input_alternatives=', "worst=worst,monitor_worst=min(values,key=lambda row:row['tube_lower_m']),input_alternatives=")
        reader.RETENTION_INPUTS=OUT/'retention_staging'
        exec(compile(source,str(spec.origin),'exec'),reader.__dict__)
    else:spec.loader.exec_module(reader)
    if final_reader:
        from cf_history import install
        install(reader)
    output_root=OUT/(('CF_M_final_retention_replay' if retention_replay else 'CF_M_final') if final_reader else ('CF_M_retention_replay' if retention_replay else 'CF_M'))
    oldsave=reader.save
    def only_new(path,value):
        relative=Path(path).relative_to(R23/'CF')
        save(output_root/relative,value)
    reader.save=only_new
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'),str(ROOT/'.worktrees/online-planner-612/scripts')])
    delta=reader.delay_bound();model=MonitorForecast()
    for tag in tags:
        dest=output_root/tag/'result.json'
        if dest.exists():
            cached=json.loads(dest.read_text())
            if cached['parameter_sha256']==model.parameter_sha256 and cached['all_requested_samples_evaluated'] and (not final_reader or(cached.get('native_binary_sha256')==model.binary_sha256 and cached.get('full_causal_pending21_history')is True)):
                print('TB2-M CF retained',tag,flush=True);continue
        result=reader.evaluate(tag,model,delta)
        result['model']='TB2-M';result['qualified']=False
        result['lookahead_policy_validation_pending']=True
        result['TB1_qualified']=False
        result['native_binary_sha256']=model.binary_sha256
        result['final_M_reader']=final_reader
        result['full_causal_pending21_history']=final_reader
        only_new(R23/'CF'/tag/'result.json',result)
    save(output_root/'index.json',dict(tags=tags,parameter_sha256=model.parameter_sha256,qualified=False,
        lookahead='Conditional on the inline per-producer-cycle guard policy; policy still must pass real-chain benches. The numerical21ms forecast itself is unchanged.',
        scope='Diagnostic CF cannot replace task windows or qualification. No future map or future unissued command was read.'))

if __name__=='__main__':
    with allocation('TB2 CF_M offline'):
        retained='--retention-replay' in sys.argv
        tags=[s for s in sys.argv[1:] if s!='--retention-replay']
        main(tags or (NEW if retained else WINDOWS+XG+NEW),retention_replay=retained)
