"""Reuse real16-smoke/static/dry-run/rehearsal steps; never runs link dedup."""
import subprocess
from pathlib import Path
from p0_driver31 import command, environment, close_rehearsal
from common31 import OUT, ROOT, WORKTREE, save, sha, time


def rehearse(attempt):
    from register_windows import register
    from deployment_identity import fingerprint
    import json
    for row in register('SMOKE'):
        receipt=json.loads((OUT/'SMOKE/qualified'/('%s_%02d.json'%(row['report_stack'],row['generated_scene_index']))).read_text())
        assert receipt['qualified'] and receipt['deployment_identity']==fingerprint(row)
    command('static29.py')
    command('aux31.py','paper')
    command('audit31.py')
    save(OUT/'DK/prelaunch_validation.json',dict(qualified=True,
         wall_ns=time.time_ns(),smokes=16,
         static_sha256=sha(OUT/'PREFLT/latest_static.json'),
         original58_check_sha256=sha(OUT/'AUX/paper36.json'),
         scope='Allows one real R-CLEAN rehearsal, not formal motion'))
    script=Path(__file__).with_name('run_task29.py')
    for cwd in (ROOT,WORKTREE):
        subprocess.run(['/usr/bin/python3','-u',str(script),'CLEAN','0',
             '--attempt',str(attempt),'--dry-run'],cwd=cwd,env=environment(),check=True)
    command('run_task29.py','CLEAN','0','--attempt',attempt)
    close_rehearsal(attempt)


def run():
    if (OUT/'P0/qualified.json').exists():
        raise RuntimeError('Do not repeat completed P0')
    if (OUT/'P0/line_stop.json').exists() or (OUT/'contact_stop.json').exists():
        raise RuntimeError('Current round stop requires recorded closure')
    before=OUT/'DK/paper_rechecks/after/completed.json'
    import json
    assert json.loads(before.read_text())['qualified']
    command('audit31.py')
    assert json.loads((OUT/'AUX/qualified.json').read_text())['qualified']
    for i in range(16):
        # These are real ready-before-arm stacks. A static16 check can only
        # inspect this round's runtimes after ALL16 exist; never seed it with
        # copied historical live qualifications.
        command('smoke29.py', i, '--attempt', 1)
        command('smoke_retention31.py','--apply')
        command('smoke_zip_delta31.py','--apply')
        save(OUT/'P0/progress.json',dict(wall_ns=time.time_ns(),
             smokes_completed=i+1,static=False,rehearsal=False))
    rehearse(1)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--rehearsal-attempt',type=int)
    args=parser.parse_args()
    if args.rehearsal_attempt:
        if args.rehearsal_attempt<2:raise RuntimeError('Resume only a new attempt')
        rehearse(args.rehearsal_attempt)
    else:run()
