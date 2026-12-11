from common34 import CODE33, HERE, OUT, TMP, save, sha

def run():
    scope=TMP/'bootstrap'
    scope.mkdir(parents=True,exist_ok=True)
    config=scope/'config.json'
    save(config,dict(code32=str(CODE33.parent/'viscdf_round32'),round_output=str(OUT),
        temporary=str(TMP/'launcher'),namespace_source_sha256=sha(HERE/'namespace34.py')))
    (scope/'sitecustomize.py').write_text(
        'import sys\n'
        f'sys.path.insert(0,{str(HERE)!r})\n'
        'from namespace34 import activate\n'
        'activate()\n'
    )
    print(config,flush=True)

if __name__=='__main__':
    run()
