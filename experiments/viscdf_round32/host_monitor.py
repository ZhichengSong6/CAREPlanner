"""Continuous external host census; no planner or ROS input modification."""
import argparse,signal
from host_control import process,checked_pause,PAUSE,monitor_identity
from round26_common import *

def descendants(rows,leaders):
    keep=set(leaders);again=True
    while again:
        old=len(keep);keep.update(r['pid']for r in rows if r['ppid']in keep);again=len(keep)!=old
    return keep

def owned_schedulers(rows,owner,reviewed=None):
    """Allow exact waiting ancestors themselves, never their sibling jobs."""
    import shlex
    bypid={r['pid']:r for r in rows};current=bypid.get(owner)
    if current is None:return set()
    def argv(r):
        try:
            values=shlex.split(r['cmdline'])
            while len(values)>1 and values[1]in('-u','-B'):values.pop(1)
            return values
        except ValueError:return []
    args=argv(current);base=Path(__file__).resolve().parent
    # The audited Round32 validator synchronously waits for exactly the
    # R-CLEAN child here. Permit that ancestor itself, never its other children.
    # A same-name process, changed script, extra argument or another cohort
    # receives no exemption from the independent-computation census.
    if len(args)>=4 and Path(args[1]).resolve()==base/'run_task29.py' and args[2:4]==['CLEAN','0']:
        parent=bypid.get(current['ppid'])
        if parent is None or parent['state']!='S':return set()
        a=argv(parent);script=base/'validate32.py'
        if reviewed is None:
            reviewed={r['file']:r['sha256']for r in json.loads((OUT/'DA/runtime_review.json').read_text())['rows']}
        child_attempt=args[args.index('--attempt')+1] if '--attempt' in args else '1'
        exact_arguments=(len(a)==2 and child_attempt=='1') or (
            len(a)==4 and a[2]=='--rehearsal-attempt' and a[3]==child_attempt and
            child_attempt.isdigit() and int(child_attempt)>=2)
        if exact_arguments and Path(a[1]).resolve()==script and reviewed.get(script.name)==sha(script):
            return {parent['pid']}
        return set()
    if len(args)<4 or Path(args[1]).resolve()!=base/'f1_task31.py':return set()
    cohort,index=args[2:4]
    try:index=int(index)
    except ValueError:return set()
    phases={'F1_REHEARSAL':'rehearsal','F1_DEV':'dev','F1_PRIME_REHEARSAL':'prime-rehearsal','F1_PRIME_DEV':'prime-dev'}
    if cohort not in phases:return set()
    if reviewed is None:
        reviewed={r['file']:r['sha256']for r in json.loads((OUT/'DA/runtime_review.json').read_text())['rows']}
    allowed=set();parent=bypid.get(current['ppid'])
    if parent is None:return allowed
    a=argv(parent);script=base/'f1_phase31.py'
    if len(a)>=3 and Path(a[1]).resolve()==script and a[2]==phases[cohort]and reviewed.get(script.name)==sha(script):
        rest=a[3:];options={}
        if len(rest)%2:return set()
        for k,v in zip(rest[::2],rest[1::2]):
            if k not in('--index','--attempt')or k in options:return set()
            options[k]=v
        if options.get('--index','0')!=str(index):return set()
        if options.get('--attempt','1')!=str(args[args.index('--attempt')+1]if '--attempt'in args else'1'):return set()
        allowed.add(parent['pid']);ancestor=bypid.get(parent['ppid'])
        if ancestor:
            a=argv(ancestor);driver=base/'f1prime_driver31.py'
            if len(a)>=2 and Path(a[1]).resolve()==driver and set(a[2:]).issubset({'--resume-disk-pause','--resume-qualified-rehearsal','--resume-remaining-formal','--check-remaining-formal'})and reviewed.get(driver.name)==sha(driver):allowed.add(ancestor['pid'])
    return allowed

def permitted_processes(rows,owner,known):
    retained={r['pid']for r in rows if (r['pid'],r['start_ticks'])in known}
    permitted=descendants(rows,retained|{owner,monitor_identity()['pid']})
    known.update((r['pid'],r['start_ticks'])for r in rows if r['pid']in permitted)
    # Scheduler ancestors are not roots for descendants and never enter
    # `known`: unrelated sibling computations remain outside the window tree.
    return permitted|owned_schedulers(rows,owner)

def run(folder,owner):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);active=True;known=set();failures=[]
    def stop(sig,frame):
        nonlocal active
        active=False
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    while active and process(owner):
        rows=[r for p in Path('/proc').glob('[0-9]*')if(r:=process(int(p.name)))]
        permitted=permitted_processes(rows,owner,known);errors=[]
        pause=json.loads(PAUSE.read_text())if PAUSE.exists()else{}
        if pause.get('leaders'):
            try:checked_pause()
            except RuntimeError as exc:errors.append(str(exc))
        foreign=[]
        for r in rows:
            if r['pid']in permitted or r['state']in('T','t','Z'):continue
            command=r['cmdline'];executable=command.split(' ',1)[0].rsplit('/',1)[-1]
            computation=(executable.startswith(('python','torch','jupyter'))and
                any(key in command for key in('CAREPlanner/','train','generate_native50','filled_swept','swept_cf')))
            if computation:
                foreign.append(r)
                # A paused/offline project calculation is not allowed even if
                # it happens to sleep at this instant. Supervisory commands
                # belong to the owner's process family instead of this list.
                errors.append('unowned project/numerical process '+str(r['pid']))
        row=dict(wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),owner_pid=owner,
            foreign_computation=foreign,errors=errors,GEN_pause_active=bool(pause.get('leaders')),
            stopped_GEN_members=[r for r in rows if r['pgid']==3594174],
            permitted_foreground_processes=[r for r in rows if r['pid']in permitted])
        with(folder/'host_census.jsonl').open('a')as f:f.write(json.dumps(row)+'\n');f.flush()
        save(folder/'host_census_live.json',row)
        if errors:
            failures.append(row)
            marker=folder/'diagnostic_abort.json'
            if not marker.exists():
                with marker.open('x')as f:json.dump(dict(reason='host_exclusivity_failed',diagnostic_abort=True,evidence=row),f);f.flush();os.fsync(f.fileno())
        time.sleep(1.)
    save(folder/'host_census_ended.json',dict(ended=True,wall_ns=time.time_ns(),failures=failures))

def summarize(folder,require_live=True):
    folder=Path(folder);rows=[json.loads(l)for l in(folder/'host_census.jsonl').open()]
    if not rows:raise RuntimeError('Empty host census')
    errors=[e for r in rows for e in r['errors']]
    gaps=[(b['monotonic_ns']-a['monotonic_ns'])/1e9 for a,b in zip(rows,rows[1:])]
    if require_live and not 0<=(time.time_ns()-rows[-1]['wall_ns'])/1e9<=3:
        raise RuntimeError('Host census died or is stale at window qualification')
    returned=folder/'launch_return.json'
    if returned.exists()and rows[-1]['wall_ns']<json.loads(returned.read_text())['wall_ns']-1_500_000_000:
        raise RuntimeError('Host census does not cover launcher completion')
    return dict(samples=len(rows),background_compute_present=bool(errors),errors=errors,
        max_census_gap_s=max(gaps,default=0.),first_wall_ns=rows[0]['wall_ns'],last_wall_ns=rows[-1]['wall_ns'],
        scope='Continuous identified GEN group stop and all-host project/numerical Python census. Foreground window tree and mandatory disk/safety/recording supervision are permitted; desktop/OS services are not classified as research calculations.')

if __name__=='__main__'and '--infrastructure-check'in __import__('sys').argv:
    from infrastructure_check31 import entry
    entry('host_monitor',__import__('sys').argv[1:]);raise SystemExit(0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('owner',type=int);a=p.parse_args();run(a.folder,a.owner)

