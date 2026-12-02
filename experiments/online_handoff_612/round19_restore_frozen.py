"""Recover only byte-identical registered binaries from retained project files."""
import argparse,gzip,os
from pathlib import Path
from round19_protocol import stage
from run_round8_regression import STUDY,load,save,digest

def run(root):
    meta=load(root/STUDY/'612_round15/c/native_xf.json');wanted={v['sha256']:(k,v) for k,v in meta['binaries'].items()};names={Path(v['file']).name for v in meta['binaries'].values()}
    found={};inodes={};dest=root/'.runtime_tmp/c629_build/frozen_recovered';dest.mkdir(parents=True,exist_ok=True)
    for base in [root/'.runtime_tmp',root/'outputs',root/'devel']:
      for folder,dirs,files in os.walk(base):
        dirs[:]=[d for d in dirs if d not in ('src','scripts','observations','contacts','qp_failures','matrices','.git','__pycache__','node_modules','evidence','trials','features')]
        for name in files:
          if name not in names and not (name.endswith('.gz') and name[:-3] in names):continue
          path=Path(folder)/name
          if not path.is_file():continue
          stat=path.stat();inode=(stat.st_dev,stat.st_ino)
          if inode in inodes:sha=inodes[inode]
          else:
            if name.endswith('.gz'):
                try:payload=gzip.decompress(path.read_bytes());sha=__import__('hashlib').sha256(payload).hexdigest()
                except (OSError,EOFError):continue
            else:sha=digest(path)
            inodes[inode]=sha
          if sha in wanted and sha not in found:
            rel,v=wanted[sha];target=dest/Path(v['file']).name
            if name.endswith('.gz'):target.write_bytes(gzip.decompress(path.read_bytes()));target.chmod(0o755)
            elif not target.exists():os.link(path.resolve(),target)
            found[sha]=dict(file=str(target),source=str(path),sha256=sha)
    report=dict(found=found,missing=[dict(rel=k,**v) for sha,(k,v) in wanted.items() if sha not in found],unique_file_inodes_scanned=len(inodes),semantic_substitutions=0)
    save(stage(root)/'xf/byte_restore.json',report);print('Registered frozen native byte recovery',len(found),'/',len(wanted),'missing',[(v['rel'],v['sha256']) for v in report['missing']],flush=True)
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
