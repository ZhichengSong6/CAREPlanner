"""Correct only a private launcher's optional terminal print, never its result."""
import ast
from common30 import *
def patch(record):
    private=Path(record['folder'])
    if private!=ROOT/'.runtime_tmp'/record['tag']:raise RuntimeError('Unowned launcher')
    p=private/'baseline/run_full48.py';old=p.read_text();a="strict=record['result']['strict_success']";b="strict=record['result'].get('strict_success')"
    if old.count(a)!=1:raise RuntimeError('Unrecognized strict_success terminal print')
    new=old.replace(a,b)
    def without_print(text):
        tree=ast.parse(text)
        for node in ast.walk(tree):
            for field,value in ast.iter_fields(node):
                if isinstance(value,list):setattr(node,field,[v for v in value if not(isinstance(v,ast.Expr)and isinstance(v.value,ast.Call)and isinstance(v.value.func,ast.Name)and v.value.func.id=='print')])
        return ast.dump(tree,include_attributes=False)
    assert without_print(old)==without_print(new)
    before=sha(p);q=p.with_name(p.name+'.round30.new');q.write_text(new);q.chmod(p.stat().st_mode);os.replace(q,p)
    save(OUT/'checks/postprint'/ (record['tag']+'.json'),dict(file=str(p),before_sha256=before,after_sha256=sha(p),only_optional_terminal_print=True,result_not_changed=True,production_binary_not_changed=True))
