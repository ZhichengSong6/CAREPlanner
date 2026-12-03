"""Read-only geometry oracle isolated from the Torch/ROS interpreter ABI."""
import argparse,base64,contextlib,ctypes,json,signal,sys
from pathlib import Path
import numpy as np

def main():
 ctypes.CDLL(None).prctl(1,signal.SIGTERM)
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
 with contextlib.redirect_stdout(sys.stderr):
  from round21_views import Search
  search=Search(a.root)
 print(json.dumps(dict(ready=True,pid=__import__('os').getpid(),authority='Read-only proposal oracle; no ROS node, command publisher, timer or safety authority')),flush=True)
 for line in sys.stdin:
  request=json.loads(line);seq=request['seq']
  try:
   known=np.unpackbits(np.frombuffer(base64.b64decode(request['known']),np.uint8),bitorder='little')[:33212].astype(bool)
   with contextlib.redirect_stdout(sys.stderr):
    if request['action']=='predict':answer=search.predict(np.asarray(request['q']),np.asarray(request['points']),known)
    elif request['action']=='select':
     blocked={tuple(q) for q in request.get('blocked_q',[])}
     answer=search.select(np.asarray(request['q']),np.asarray(request['points']),known,allowed=lambda q:tuple(q) not in blocked,max_trials=16)
    else:raise ValueError('Unknown read-only request')
   result=dict(seq=seq,answer=answer)
  except Exception as e:result=dict(seq=seq,error=type(e).__name__+': '+str(e))
  print(json.dumps(result,separators=(',',':')),flush=True)
if __name__=='__main__':main()
