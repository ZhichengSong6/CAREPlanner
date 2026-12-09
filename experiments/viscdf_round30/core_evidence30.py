"""Read immutable historical paper packets without rewriting or unpacking them."""
import csv,io,re,zipfile
import numpy as np
from common30 import *
class Core:
    def __init__(self,tag):
        self.tag=tag;self.path=R29/'paper_windows/round29'/(tag+'.zip');self.z=zipfile.ZipFile(self.path)
    def read(self,name):return self.z.read(name)
    def json(self,name):return json.loads(self.read(name))
    def jsonl(self,name):return[json.loads(l)for l in self.read(name).splitlines()if l.strip()]
    def messages(self,name,lo=None,hi=None):
        if name not in self.z.namelist():return[]
        rows=[]
        for r in csv.DictReader(io.StringIO(self.read(name).decode())):
            t=int(r['%time'])
            if(lo is not None and t<lo)or(hi is not None and t>hi):continue
            text=','.join([r.get('field.data','')]+r.get(None,[]));fields=dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)',text))
            rows.append((t,fields,text))
        return rows
    def close(self):self.z.close()
def source_lines(path,lo,hi):
    p=Path(path);lines=p.read_text().splitlines();return dict(file=str(p),sha256=sha(p),first_line=lo,last_line=hi,text='\n'.join(lines[lo-1:hi]))
