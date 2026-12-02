"""Complete the required derivatives before reducing redundant working copies."""
import argparse
from pathlib import Path
from round18_score import run as score
from round18_qp_boxes import run as qp
from round18_ta import run as task
from round18_online_lv import run as liveness
from round18_sim_liveness import run as gates
from round18_latency import run as latency
from round18_snapshots import run as snapshots
from round18_retention_finish import run as seal
from round18_minimal_maps import run as compact
from round18_duplicate_bags import run as duplicates

def run(root,tag):
 score(root,tag);qp(root,tag);task(root,tag);liveness(root,tag)
 gates(root,tag);latency(root,tag);snapshots(root,tag)
 # Only discard map frames which no recorded consumer read. Rerun the joins
 # against the remaining original compressed blocks before sealing them.
 compact(root,tag);snapshots(root,tag);seal(root,tag);duplicates(root)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
