"""Run narrowly adapted historical helpers without editing their files."""
import importlib
from pathlib import Path
import types

from common35 import CODE34, OUT, TMP


def adapted(name, replacements=(), **globals_):
    reference=importlib.import_module(name)
    source=Path(reference.__file__)
    code=source.read_text()
    for old,new in replacements:
        if code.count(old)!=1:
            raise RuntimeError('Historical helper drifted: '+name)
        code=code.replace(old,new,1)
    module=types.ModuleType('round35_'+name)
    module.__file__=str(source)
    exec(compile(code,str(source),'exec'),module.__dict__)
    module.__dict__.update(globals_)
    return module


def known_prearm():
    return adapted('km_prearm',[("('c642r34rhk','c642r34km')","('c642r35rhk','c642r35km')")])


def retention():
    return adapted('window_retention',[("tag.startswith('c642r34')","tag.startswith('c642r35')")],OUT=OUT,TMP=TMP)
