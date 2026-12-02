"""Recover deleted diagnostic source bytes by their retained SHA256, never by assumption."""
import argparse,hashlib,json,os,subprocess,tempfile
from pathlib import Path
from run_round8_regression import STUDY,load,save
from c1_install_probe import instrument,CPP,HDR,LOCAL_HDR
from round11_clock_consumers import TRANSFORMS
from round11_clock_install import source_bound_lease

def sha(data):return hashlib.sha256(data).hexdigest()

def recover(root):
 w=Path(__file__).resolve().parents[2];out=root/STUDY/'612_round16/resume';out.mkdir(parents=True,exist_ok=True)
 old=load(root/STUDY/'612_round16/c/native_fixes.json');base=root/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
 folder=root/'.runtime_tmp/c626_resume/G2_Round16_F_resume';tree=folder/'tree';found={};missing=[]
 ports=load(w/'experiments/online_handoff_612/round11_clock_port/versions.json')
 leases=load(w/'experiments/online_handoff_612/round11_clock_port/transport.json')
 def candidates(rel):
  if rel==str(CPP):yield 'C1(current source)',instrument((w/CPP).read_text(),(w/HDR).read_text())[0].encode()
  if rel==str(LOCAL_HDR):yield 'C1 read-only header',(w/'experiments/online_handoff_612/c1_hold_probe.hpp').read_bytes()
  for parent in (w,base,root):
   p=parent/rel
   if p.is_file():yield str(p),p.read_bytes()
  revs=subprocess.check_output(['git','log','--all','--format=%H','--',rel],cwd=w,text=True).splitlines()
  for rev in revs:
   result=subprocess.run(['git','show',rev+':'+rel],cwd=w,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
   if result.returncode==0:yield rev,result.stdout
 def variants(rel,label,data):
  yield label,data
  if sha(data) in leases.get(rel,{}):yield label+'+registered source-bound lease',source_bound_lease(rel,data)
  if rel.endswith('phaseC4_4_verified_regime_planner.launch'):
   source=subprocess.check_output(['git','show','f7c409c:'+rel],cwd=w)
   start=b'  <node if="$(optenv CARE_REQUEST_INVARIANT false)"'
   if start not in data and data.count(b'</launch>')==1:
    block=start+source.split(start,1)[1].split(b'  </node>',1)[0]+b'  </node>\n'
    yield label+'+registered C2 node',data.replace(b'</launch>',block+b'</launch>')
  if rel in TRANSFORMS:
   try:yield label+'+registered clock consumer',TRANSFORMS[rel](data.decode()).encode()
   except (ValueError,IndexError):pass
  entry=ports.get(sha(data))
  if entry and entry[0]==rel:
   with tempfile.NamedTemporaryFile() as f:
    f.write(data);f.flush()
    run=subprocess.run(['patch','-s','--fuzz=0','-o','-',f.name,str(w/'experiments/online_handoff_612/round11_clock_port'/entry[1])],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
   if run.returncode==0:
    yield label+'+registered deadline patch',run.stdout
    if sha(run.stdout) in leases.get(rel,{}):yield label+'+registered deadline and lease',source_bound_lease(rel,run.stdout)
 for rel,expected in {**old['pristine_sha256'],**old['changed_sources']}.items():
  cached=out/'source_bytes'/rel
  if cached.is_file() and sha(cached.read_bytes())==expected:found[rel]=dict(source='verified recovery cache',sha256=expected);continue
  seen=set();hit=None
  for label,data in candidates(rel):
   for origin,value in variants(rel,label,data):
    digest=sha(value)
    if digest in seen:continue
    seen.add(digest)
    if digest==expected:hit=(origin,value);break
   if hit:break
  if hit:
   cached.parent.mkdir(parents=True,exist_ok=True);cached.write_bytes(hit[1]);found[rel]=dict(source=hit[0],sha256=expected)
  else:missing.append(rel)
  print(rel,'verified' if hit else 'UNRESOLVED',flush=True)
  save(out/'source_recovery.json',dict(found=found,missing=missing,required=len({**old['pristine_sha256'],**old['changed_sources']}),no_runtime_started=True))
 save(out/'source_recovery.json',dict(found=found,missing=missing,required=len({**old['pristine_sha256'],**old['changed_sources']}),no_runtime_started=True))
 return found,missing

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args();recover(a.workspace)
