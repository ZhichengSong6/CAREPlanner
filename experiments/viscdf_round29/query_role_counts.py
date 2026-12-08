"""Count actual V1 queries by consumer, keeping D4 measurements separate."""
import json
from pathlib import Path

def counts(folder,lo,hi):
    result={k:0 for k in('selection_VisCDF_queries','guidance_VisCDF_queries','safety_VisCDF_queries',
                        'measurement_VisCDF_queries','warmup_VisCDF_queries','unclassified_VisCDF_queries')}
    names={'selection':'selection','guidance':'guidance','safety':'safety',
           'selected_pose_measurement':'measurement','warmup':'warmup','unclassified':'unclassified'}
    for path in(Path(folder)/'viscdf_audit').glob('queries_*.jsonl'):
        for line in path.open():
            row=json.loads(line)
            if row.get('source')!='viscdf'or row.get('ros_ns')is None or not lo<=row['ros_ns']<=hi:continue
            result[names.get(row.get('role'),'unclassified')+'_VisCDF_queries']+=1
    return result
