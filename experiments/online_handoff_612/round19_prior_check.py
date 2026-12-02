"""Verify the preregistered prior cell-by-cell against the actual pre-arm map."""
from pathlib import Path
import numpy as np
from round19_protocol import stage
from round19_snapshots import backing,records,blob
from run_round8_regression import load,save,digest

def run(root,tag,row,clock):
 out=stage(root);prefix=out/'snapshots'/tag/'float_map';expected=set(load(Path(row['matched_prior_file']))['cells']);arm=clock['arm_clock_ns']
 versions=[r for r in records(Path(str(prefix)+'.versions.jsonl')) if int(r['ros_ns'])<=arm]
 if not versions:raise ValueError('No actual pre-arm full-floating map')
 last=max(versions,key=lambda r:(int(r['ros_ns']),int(r['snapshot_key'].rsplit(':',1)[1])))
 file,index=backing(prefix);entries={r['sha256']:r for r in records(Path(index))};entry=entries[last['sha256']];raw=blob(file,int(entry['offset']),last['sha256'])
 boot=np.ndarray((33212,),dtype='<f4',buffer=raw,offset=57+16,strides=(135,));actual=set(np.flatnonzero(boot>.5));assert raw[56] in (0,1)
 result=dict(tag=tag,expected_cells=len(expected),actual_cells=len(actual),missing=sorted(expected-actual),unexpected=sorted(actual-expected),passed=actual==expected,
   expected_file=str(row['matched_prior_file']),expected_sha256=digest(Path(row['matched_prior_file'])),actual_snapshot=last,prior_active=bool(raw[56]),source='Last actual immutable full-float snapshot preceding task arm; exact bootstrap cell IDs, not a post-hoc count-only waiver.')
 save(out/'prior_checks'/(tag+'.json'),result)
 if not result['passed']:raise ValueError('Actual startup prior differs from prospective cell set')
 return result
