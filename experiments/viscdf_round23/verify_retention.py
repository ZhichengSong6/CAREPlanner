"""Read-only identity check after authorized budget retirement."""
import json
import subprocess
from common import ROOT, STUDY, OLD, OUT, sha, save

def run():
    rows=[]
    baseline=json.loads((OUT/'controller/baseline.json').read_text())
    for row in baseline['windows']:
        actual=sha(row['archive']);rows.append(dict(path=row['archive'],sha256=actual,expected=row['archive_sha256'],matches=actual==row['archive_sha256']))
    specific=[(STUDY/'612_round21/views/library.npz','1203b9d5739b29a5341a46960ac8982ac64ee695a5cd110c0240e9f6b7ddd9b9'),
        (ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt','4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'),
        (ROOT/'src/care_visibility_cdf/checkpoints/exp1_yiming_k500_fov_signed/final.pt','fea15cb71b278b9d003337d200f3796ccbbe8a59106287a8ea85abb2c89cb0df'),
        (ROOT/'/opt/ros/noetic/lib/libvelocity_controllers.so','2ea5870637e13d4ae7f17bfea992be95f9f91e577f45ea08b33c0e2c4e7fe7c6')]
    protocol=json.loads((OUT/'protocol.json').read_text())
    specific.append((STUDY/'612_round21/online_stop.json',protocol['preserved_612_stop_sha256']))
    for file,wanted in specific:
        actual=sha(file);rows.append(dict(path=str(file),sha256=actual,expected=wanted,matches=actual==wanted))
    archived=ROOT/'.worktrees/online-planner-612'
    head=subprocess.check_output(['git','-C',str(archived),'rev-parse','HEAD'],text=True).strip()
    status=subprocess.check_output(['git','-C',str(archived),'status','--porcelain'],text=True)
    passed=all(r['matches'] for r in rows) and head==protocol['archived_612_commit'] and not status
    xd=[]
    for directory in sorted((STUDY/'612_round20/retained').glob('*xd*')):
        for file in directory.glob('*.zip'):xd.append(dict(path=str(file),sha256=sha(file),bytes=file.stat().st_size))
    if not xd:raise RuntimeError('Protected XD archives missing')
    save(OUT/'checks/protected_retention.json',dict(passed=passed,rows=rows,archived_612_head=head,
        archived_612_status=status,XD_archives_present=xd,
        XD_scope='Current hashes; deletion plans explicitly exclude every XD path. No new baseline hash is represented as a historical comparison.'))
    if not passed:raise RuntimeError('Protected identity changed')
    print('protected hashes',len(rows),'verified; XD archives',len(xd),'present; 612 clean')

if __name__=='__main__':run()
