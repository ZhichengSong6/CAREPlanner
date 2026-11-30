"""Export existing effective observation margins without changing native behavior."""
import csv,json
from pathlib import Path
from zipfile import ZipFile
from run_round8_regression import STUDY,load,save
from slow_motion_attribution import archive_case,messages


def report(root):
    directory=root/STUDY/'612_round13';summaries=[];events=[]
    for group in ('c','route_diagnostic'):
        for history in sorted((directory/group/'attempts').glob('*.json')):
            completed=[r for r in load(history) if r.get('rtf')]
            if not completed:continue
            run=completed[-1];tag=run['tag']
            clock=load(directory/group/'timing'/tag/'task_clock.json');arm=clock['arm_clock_ns']
            _,archive,_=archive_case(root,tag);previous=None;values=[];changes=[]
            with ZipFile(archive) as z:
                for stamp,data in messages(z,'local_planner_summary'):
                    if not arm<=stamp<arm+60_000_000_000:continue
                    if 'visibility_obligation_cdf_margin' not in data:continue
                    value=float(data['visibility_obligation_cdf_margin']);values.append(value)
                    if previous is None or value!=previous:
                        row=dict(tag=tag,ros_ns=stamp,elapsed_sim_s=(stamp-arm)/1e9,margin_m=value,
                            configured_m=data.get('visibility_obligation_cdf_margin_configured'),
                            decreased=previous is not None and value<previous,
                            event=data.get('event'),mode_epoch=data.get('mode_epoch'),
                            obligation_id=data.get('visibility_obligation_id'))
                        changes.append(row);events.append(row)
                    previous=value
            summaries.append(dict(tag=tag,records=len(values),minimum_m=min(values) if values else None,
                maximum_m=max(values) if values else None,changes=changes,
                scope='Summary event timestamps; not continuous between summary publications'))
    save(directory/'obligation_margin_timeline.json',summaries)
    if events:
        with (directory/'obligation_margin_timeline.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(events[0]));writer.writeheader();writer.writerows(events)
    print(json.dumps([{k:v for k,v in row.items() if k!='changes'} for row in summaries]))


if __name__=='__main__':
    import sys;report(Path(sys.argv[1]))
