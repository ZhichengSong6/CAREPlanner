"""Freeze a narrow deletion plan; existing protection and actual reads win.

No recursive directory removal. The apply action requires a completed original
58-table numerical replay and exact pre-existing byte identities. Every file
gets an intent/commit journal row; no broad glob is evaluated during deletion.
"""
import argparse
import ast
import collections
import re
from common32 import *
from disk32 import Policy


def attempted_reads(trace):
    absolute=set();basenames=set();unresolved=[]
    pattern=re.compile(r'\b(?:open|openat|openat2|creat|execve|execveat)\(')
    for line in Path(trace).read_text(errors='strict').splitlines():
        if not pattern.search(line):continue
        quoted=re.search(r'"(?:\\.|[^"\\])*"',line)
        if quoted is None:
            if re.search(r'\)\s+=\s*[0-9]+',line):unresolved.append(line)
            continue
        try:name=ast.literal_eval(quoted.group())
        except (SyntaxError,ValueError):
            unresolved.append(line);continue
        if not isinstance(name,str):unresolved.append(line);continue
        # Retain attempted opens too, regardless of errno/unfinished status.
        # Basename matching conservatively covers relative and dirfd paths.
        basenames.add(Path(name).name)
        if name.startswith('/'):absolute.add(str(Path(name)))
    if unresolved:raise RuntimeError('Unresolved file access; no deletion '+str(unresolved[:2]))
    return absolute,basenames


def load_policy():
    d=json.loads((OUT/'DK/protection_rules.json').read_text())
    return Policy(ROOT,d['explicit'],d['prefixes'],d['window_rounds'])


def frozen_parent():
    parent=R31/'PKG/v4/manifest.json'
    assert sha(parent)==json.loads((OUT/'DR/authority.json').read_text())['parent_manifest_sha256']
    d=json.loads(parent.read_text())
    for r in d['inputs']+d['outputs']:
        if not Path(r['file']).is_file() or sha(r['file'])!=r['sha256']:
            raise RuntimeError('Protected v4 mismatch '+r['file'])
    return d


def plan():
    destination=OUT/'DK/deletion_plan.json'
    if destination.exists():raise RuntimeError('Retirement plan already frozen')
    proof=OUT/'DK/paper_rechecks/before/completed.json'
    assert json.loads(proof.read_text())['original58_recomputed_equal']==58
    inventory=json.loads((OUT/'DK/inventory.json').read_text());policy=load_policy()
    frozen_parent()
    absolute,basenames=attempted_reads(OUT/'DK/paper_rechecks/before/actual_reads.strace')
    candidates=json.loads((OUT/'DK/candidates_unhashed.json').read_text())['rows']
    rows=[];skipped=[]
    for old in candidates:
        p=Path(old['file']);category=policy.category(p)
        if not category:
            skipped.append(dict(file=str(p),reason='Protection now wins or original file no longer eligible'));continue
        if str(p)in absolute or p.name in basenames:
            skipped.append(dict(file=str(p),reason='Observed historical recomputation read or conservative relative-path basename match'));continue
        s=p.lstat()
        if (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(old['dev'],old['ino'],old['bytes'],old['mtime_ns']):
            raise RuntimeError('Candidate changed since inventory '+str(p))
        rows.append(dict(old,category=category,sha256=sha(p)))
    aliases=collections.defaultdict(list)
    for row in rows:aliases[(row['dev'],row['ino'])].append(row)
    released=collections.Counter()
    for group in aliases.values():
        if len(group)==group[0]['nlink']:released[group[0]['category']]+=group[0]['allocated']
    # Directory entries are retained so legacy glob-based generation statistics
    # remain reproducible. Only listed file payloads can be removed.
    rows.sort(key=lambda r:(r['category'],r['file']))
    value=dict(wall_ns=time.time_ns(),rows=rows,files=len(rows),
        expected_unique_allocated_released_bytes=sum(released.values()),
        expected_released_by_category=dict(released),protected_candidates_skipped=skipped,
        initial_missing_protected=inventory['protected_paths_missing_at_initial_inventory'],
        before_numerical_replay_sha256=sha(proof),inventory_sha256=sha(OUT/'DK/inventory.json'),
        protected_rules_sha256=sha(OUT/'DK/protection_rules.json'),
        actual_read_trace_sha256=sha(OUT/'DK/paper_rechecks/before/actual_reads.strace'),
        no_directory_deletion=True,no_hardlink_dedup=True,no_deletion_yet=True,
        authority='Round32 P0.1 six explicit retirement categories only')
    save(destination,value);save(OUT/'DK/deletion_plan_SHA.json',dict(file=str(destination),sha256=sha(destination)))
    print('DELETION_PLAN',len(rows),'expected_GB',sum(released.values())/1e9,
          'missing_protected',len(value['initial_missing_protected']),'SHA',sha(destination),flush=True)


def apply():
    p=OUT/'DK/deletion_plan.json';value=json.loads(p.read_text())
    assert sha(p)==json.loads((OUT/'DK/deletion_plan_SHA.json').read_text())['sha256']
    if value['initial_missing_protected']:
        raise RuntimeError('Protected paths already missing at inventory; retain stop and ask user after unaffected offline work')
    if (OUT/'DK/deletion_started.json').exists():raise RuntimeError('Never repeat irreversible apply automatically')
    frozen_parent();policy=load_policy()
    for row in value['rows']:
        q=Path(row['file']);s=q.lstat()
        if q.is_symlink()or policy.category(q)!=row['category']:
            raise RuntimeError('Deletion policy changed '+str(q))
        if (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)!=(row['dev'],row['ino'],row['bytes'],row['mtime_ns'])or sha(q)!=row['sha256']:
            raise RuntimeError('Candidate changed before deletion '+str(q))
    save(OUT/'DK/deletion_started.json',dict(wall_ns=time.time_ns(),plan_sha256=sha(p),files=value['files']))
    with (OUT/'DK/deleted.jsonl').open('x') as ledger:
        for start in range(0,len(value['rows']),128):
            batch=value['rows'][start:start+128]
            for row in batch:
                ledger.write(json.dumps(dict(file=row['file'],sha256=row['sha256'],intent_wall_ns=time.time_ns(),category=row['category']))+'\n')
            ledger.flush();os.fsync(ledger.fileno())
            for row in batch:
                Path(row['file']).unlink()
                ledger.write(json.dumps(dict(file=row['file'],committed_wall_ns=time.time_ns()))+'\n')
            ledger.flush();os.fsync(ledger.fileno())
    frozen_parent()
    save(OUT/'DK/deletion_completed.json',dict(wall_ns=time.time_ns(),plan_sha256=sha(p),
         files=value['files'],protected_v4_unchanged=True,directory_structure_preserved=True,
         after58_numerical_replay_still_required=True))
    print('RETIREMENT_COMPLETED',value['files'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','apply']);a=p.parse_args()
    (plan if a.action=='plan'else apply)()
