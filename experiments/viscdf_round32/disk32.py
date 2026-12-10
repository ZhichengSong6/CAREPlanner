"""Round32 inventory and narrow, precedence-tested retirement policy.

Inventory never unlinks. The separately frozen plan is a per-file intent, not
permission to remove directories or their unlisted future contents. References
in the parent paper, DEPS, active builds and diagnostic captures win conflicts.
"""
import argparse
import collections
import gzip
import re
import stat
from common32 import *

DIAGNOSTICS = frozenset(('c641dg04019e1retry2', 'c641dg06023e1',
    'c641dg19026e1', 'c641dg26028e1', 'c641dg39026e1', 'c641dgold015n1'))
RESOLVED = frozenset(('c636etp010e1','c636etp010e1retry1',
    'c637etp010e1','c637etp010e1retry1','c637etp010e1retry2',
    'c639avr023e1','c639avrg023e1','c636rg019e1'))
RAW = frozenset(('.bag','.bin','.npz','.npy','.zip','.pbstream',
                 '.lz4blocks','.dblocks','.pcap','.db'))
REPORT_WORDS = ('summary','report','manifest','metrics','sha256','statistics',
                'result','qualification','certificate','outcome','checkpoint')


def deps_paths(value):
    """Accept the two actual historical whitelist formats, reject bad rows."""
    rows = []
    for name in value.get('protected_paths', []):
        if not isinstance(name,str):
            raise ValueError('Invalid historical protected path')
        rows.append(name)
    for row in value.get('files', []):
        if not isinstance(row,dict) or not isinstance(row.get('file'),str):
            raise ValueError('Invalid historical file receipt')
        rows.append(row['file'])
    return rows


class Policy:
    def __init__(self, root, explicit, prefixes, window_rounds=None):
        self.root = Path(root).absolute()
        self.explicit = {str(Path(k).absolute()):v for k,v in explicit.items()}
        self.prefixes = {Path(k).absolute():v for k,v in prefixes.items()}
        self.window_rounds = window_rounds or {}

    def protected(self,p,resolved=None):
        p = Path(p).absolute()
        resolved = p.resolve() if resolved is None else resolved
        if not under(p,self.root) or not under(resolved,self.root):
            return 'outside project; never touch'
        if '.git' in p.parts or any(x in p.parts for x in ('.agents','.codex','.aws')):
            return 'git/history/private agent configuration'
        if str(p) in self.explicit:
            return self.explicit[str(p)]
        if str(resolved) in self.explicit:
            return self.explicit[str(resolved)]
        for base,reason in self.prefixes.items():
            if under(p,base) or under(resolved,base):
                return reason
        if any(tag in p.parts for tag in DIAGNOSTICS):
            return 'Round31 six diagnostic captures, all retained bytes'
        parts=p.parts
        if any(parts[i]=='runtime' and parts[i+1] in ('src','devel','scripts')
               for i in range(len(parts)-1)):
            return 'static deployment mirror; SHA-preserving image plan only'
        if any(k in p.parts for k in ('paper_windows','decision_audit','private_diagnostics',
                                      'smoke_retention','PKG','DR','LC')):
            return 'paper/core/audit/report/decision evidence'
        if p.suffix=='.zip' and 'core' in p.name.lower():
            return 'core packet, irrespective of historical directory naming'
        if p.suffix.lower() in ('.pt','.pth','.onnx','.safetensors','.h5','.hdf5'):
            return 'model or training artifact'
        if any(w in p.name.lower() for w in REPORT_WORDS):
            return 'report/summary/SHA/certificate/checkpoint'
        return None

    def category(self,p):
        p = Path(p).absolute()
        if self.protected(p) or p.is_symlink() or not p.is_file():
            return None
        return self._category_unprotected_regular(p)

    def _category_unprotected_regular(self,p):
        # Pure taxonomy, not deletion authorization. Inventory may use its
        # already checked lstat/parent resolution; apply always calls category.
        parts=p.parts
        # Retain empty candidate directories too: legacy summary counts them.
        if 'DEVB' in parts and 'candidates' in parts and p.suffix.lower() in RAW:
            return '1_rejected_devB_raw'
        if ('search' in parts and 'P1' in parts and
            any(x in parts for x in ('intermediate','tmp','scratch'))):
            return '2_path_search_intermediate'
        if (any(x.startswith('hardlinks') for x in parts) and
            any(x in parts for x in ('backup','backups','staging','restore_tmp'))):
            return '3_hardlink_transaction_staging'
        if p.suffix.lower() not in RAW:
            return None
        if any(tag in parts for tag in RESOLVED) or any(x.startswith('c638sm') for x in parts):
            return '4_resolved_old_capture_raw'
        tags=[x for x in parts if x in self.window_rounds]
        if not tags:
            return None
        rn=self.window_rounds[tags[0]]
        if rn<=25:
            return '5_old_window_raw'
        if rn in (30,31):
            return '6_round30_31_nondiagnostic_raw'
        return None


def protections():
    explicit={};prefixes={ROOT/'.git':'git history', ROOT/'.worktrees':'source worktrees',
        ROOT/'experiments':'source', ROOT/'src':'model/training/source',
        OUT:'current Round32 data', TMP:'current Round32 scratch/shared images',
        STUDY/'viscdf_round23/disk_v2':'resident disk monitor',
        STUDY/'viscdf_round25/GEN_versions':'original39 GEN worlds and proofs'}
    for rn,name in [(28,'whitelist_extension.json'),(29,'whitelist_append29.json')]:
        p=STUDY/('viscdf_round'+str(rn))/'DEPS'/name
        explicit[str(p)]='DEPS authority'
        for name in deps_paths(json.loads(p.read_text())):
            q=Path(name)
            if under(q,ROOT):
                # A directory-open receipt protects the directory itself, not
                # every descendant. No directory is ever removed by this tool.
                explicit[str(q)]='DEPS actual opened path'
                if q.exists():explicit[str(q.resolve())]='DEPS resolved path'
    parent=R31/'PKG/v4/manifest.json';m=json.loads(parent.read_text())
    explicit[str(parent)]='parent v4 manifest'
    for row in m['inputs']+m['outputs']:
        explicit[row['file']]='v4 paper input/output'
        explicit[str(Path(row['file']).resolve())]='v4 resolved input/output'
    for p in (OUT/'c').glob('native_*.json'):
        m=json.loads(p.read_text());prefixes[Path(m['source_tree']).parent]='active build tree'
        for row in m['binaries'].values():
            explicit[row['file']]='active/frozen binary'
            explicit[str(Path(row['file']).resolve())]='active binary resolved'
    prefixes[TMP.parent/'viscdf_round31/F1']='preserved initial F1 build'
    devb=json.loads((R31/'DEVB/evaluation_manifest.json').read_text())
    for scene in devb['scenes']:
        prefixes[Path(scene['native50_path_file']).parent]='dev-B final accepted world/proof'
    rounds={}
    for rn in range(22,32):
        folder=STUDY/('viscdf_round'+str(rn))/'windows'
        for p in folder.glob('*/prepared.json'):
            rounds[p.parent.name]=max(rn,rounds.get(p.parent.name,0))
    policy=Policy(ROOT,explicit,prefixes,rounds)
    save(OUT/'DK/protection_rules.json',dict(explicit=explicit,
        prefixes={str(k):v for k,v in prefixes.items()},window_rounds=rounds,
        v4_inputs=5944,v4_outputs=58,directory_deletion_forbidden=True,
        input_reference_wins_category_conflict=True))
    return policy


def inventory():
    assert (OUT/'protocol.json').exists()
    target=OUT/'DK/files.jsonl.gz'
    if target.exists():raise RuntimeError('Never overwrite frozen inventory')
    policy=protections();seen=set();top={};categories=collections.Counter();candidates=[]
    count=0;logical=allocated=0
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=1) as stream:
        for parent,dirs,names in os.walk(ROOT,followlinks=False):
            if under(Path(parent),OUT):dirs[:]=[];continue
            dirs[:]=[x for x in dirs if not Path(parent,x).is_symlink()]
            resolved_parent=Path(parent).resolve()
            for name in names:
                p=Path(parent,name)
                try:s=p.lstat()
                except FileNotFoundError:continue
                if not (stat.S_ISREG(s.st_mode) or stat.S_ISLNK(s.st_mode)):continue
                resolved=p.resolve() if stat.S_ISLNK(s.st_mode) else resolved_parent/name
                reason=policy.protected(p,resolved)
                category=policy._category_unprotected_regular(p) if not reason and stat.S_ISREG(s.st_mode) else None
                row=dict(file=str(p),bytes=s.st_size,allocated=s.st_blocks*512,
                    dev=s.st_dev,ino=s.st_ino,nlink=s.st_nlink,mtime_ns=s.st_mtime_ns,
                    symlink=stat.S_ISLNK(s.st_mode),protected=reason,category=category)
                stream.write((json.dumps(row,separators=(',',':'))+'\n').encode())
                key=(s.st_dev,s.st_ino);unique=key not in seen;seen.add(key)
                charge=s.st_blocks*512 if unique else 0;allocated+=charge;logical+=s.st_size;count+=1
                label=p.relative_to(ROOT).parts[0]
                t=top.setdefault(label,dict(allocated=0,logical=0,files=0,categories=collections.Counter()))
                t['allocated']+=charge;t['logical']+=s.st_size;t['files']+=1
                t['categories'][reason or category or 'retained_out_of_scope']+=charge
                if category:
                    categories[category]+=charge;candidates.append(row)
                if count%100000==0:print('INVENTORY_FILES',count,flush=True)
    missing=[]
    for name,reason in policy.explicit.items():
        if not Path(name).exists():missing.append(dict(file=name,reason=reason))
    value=dict(wall_ns=time.time_ns(),files=count,logical_bytes=logical,
        unique_file_allocated_bytes=allocated,top_directories=[dict(path=str(ROOT/k),**v)
            for k,v in sorted(top.items(),key=lambda kv:kv[1]['allocated'],reverse=True)],
        eligible_allocated_by_category=dict(categories),candidate_files=len(candidates),
        protected_paths_missing_at_initial_inventory=missing,
        inventory_sha256=sha(target),protection_rules_sha256=sha(OUT/'DK/protection_rules.json'),
        no_deletion_performed=True)
    save(OUT/'DK/inventory.json',value)
    save(OUT/'DK/candidates_unhashed.json',dict(rows=candidates,no_deletion_performed=True))
    print('INVENTORY_COMPLETE',count,'unique_file_GB',allocated/1e9,
          'eligible_GB',sum(categories.values())/1e9,'missing_protected',len(missing),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['inventory']);a=p.parse_args()
    inventory()
