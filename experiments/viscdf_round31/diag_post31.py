"""Review one already-closed diagnostic; never starts or repeats a window."""
import sys
from common31 import *
def run(tag):
    from p0_driver31 import command,environment
    ended=OUT/'windows'/tag/'host_census_ended.json'
    if not ended.exists() or not json.loads(ended.read_text()).get('ended'):
        raise RuntimeError('Window is not closed: no review, mutation, scoring or retry is permitted yet')
    command('finalize_window.py',tag,'--closed-review')
    folder=OUT/'windows'/tag;r=json.loads((folder/'result.json').read_text())
    if not r['reached']:
        import subprocess
        inspect=subprocess.run(['/usr/bin/python3','-c',"from attribution29 import inspect;import sys,json;print(json.dumps(inspect(sys.argv[1])))",tag],env=environment(),capture_output=True,text=True,check=True)
        e=json.loads(inspect.stdout);last=e['last_progress_1mm_s']
        category='still_progressing'if last>=55 else'no_progress'
        explanation=('At least1mm additional goal progress was last observed at %.3fs; native final hold/event counts and full1ms physical states are retained. This is a diagnostic window, excluded from arrival-rate inference.'%last)
        command('attribution29.py',tag,'--category',category,'--explanation',explanation)
    command('diagnostic_retention31.py',tag)
    command('retention29.py',tag)
    save(OUT/'P3/closed_reviews'/(tag+'.json'),dict(qualified=True,result_sha256=sha(folder/'result.json'),diagnostic_only=True,formal_result_eligible=False))
if __name__=='__main__':run(sys.argv[1])
