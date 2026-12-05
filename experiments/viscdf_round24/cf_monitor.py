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
    def __init__(self):super().__init__('M')
    def evaluate(self,*args):
        result=super().evaluate(*args)
        result['lookahead_contract']='Producer guards proposed constant100Hz frame before release. Frozen21ms consists of next10ms guard period plus maximum11ms measured stop chain. No later nominal frame may pass without a new guard.'
        return result

def main(tags):
    spec=importlib.util.spec_from_file_location('_tb2_causal_reader',WORKTREE/'experiments/viscdf_round23/cf_tb1.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    oldsave=reader.save
    def only_new(path,value):
        relative=Path(path).relative_to(R23/'CF')
        save(OUT/'CF_M'/relative,value)
    reader.save=only_new
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'),str(ROOT/'.worktrees/online-planner-612/scripts')])
    delta=reader.delay_bound();model=MonitorForecast()
    for tag in tags:
        dest=OUT/'CF_M'/tag/'result.json'
        if dest.exists():
            cached=json.loads(dest.read_text())
            if cached['parameter_sha256']==model.parameter_sha256 and cached['all_requested_samples_evaluated']:
                print('TB2-M CF retained',tag,flush=True);continue
        result=reader.evaluate(tag,model,delta)
        result['model']='TB2-M';result['qualified']=False
        result['lookahead_policy_validation_pending']=True
        result['TB1_qualified']=False
        only_new(R23/'CF'/tag/'result.json',result)
    save(OUT/'CF_M/index.json',dict(tags=tags,parameter_sha256=model.parameter_sha256,qualified=False,
        lookahead='Conditional on the inline per-producer-cycle guard policy; policy still must pass real-chain benches. The numerical21ms forecast itself is unchanged.',
        scope='Diagnostic CF cannot replace task windows or qualification. No future map or future unissued command was read.'))

if __name__=='__main__':
    with allocation('TB2 CF_M offline'):
        main(sys.argv[1:] or WINDOWS+XG+NEW)
