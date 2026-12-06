"""Bind fixed GEN development tasks to the already immutable logging-only actor.

This creates a deployment alias only. Scene/task identities and source/binary
bytes stay unchanged; all ablation and brake switches remain disabled in F0L.
"""
import copy
from round25_common import *

def immutable(path,value):
    if path.exists():
        if json.loads(path.read_text())!=value:raise RuntimeError('Existing GEN deployment identity differs')
    else:save(path,value)

def run():
    from verify_gen import run as verify
    from register_windows import register,registration_file
    verify();manifest=OUT/'c/native_F0L_scope2.json';actor=json.loads(manifest.read_text())
    tree=TMP/'AVX_final/tree'
    if Path(actor['source_tree'])!=tree or actor.get('mode')!='F0L':raise RuntimeError('GEN must use accepted immutable scope2 F0L')
    for path,digest in actor['changed_sources'].items():
        if sha(tree/path)!=digest:raise RuntimeError('Enrolled logging-only source changed')
    for row in actor['binaries'].values():
        if sha(row['file'])!=row['sha256']:raise RuntimeError('Enrolled logging-only binary changed')
    register('GEN');source=registration_file('GEN');original=json.loads(source.read_text());deployment=copy.deepcopy(original)
    for row in deployment['rows']:row.update(runtime_build_dir=str(tree.parent),native_record=manifest.name)
    for before,after in zip(original['rows'],deployment['rows']):
        if {k:v for k,v in before.items()if k not in('runtime_build_dir','native_record')}!={k:v for k,v in after.items()if k not in('runtime_build_dir','native_record')}:raise RuntimeError('GEN task identity changed')
    target=OUT/'windows/deployment_GEN_scope2.json';immutable(target,deployment)
    immutable(OUT/'windows/active_deployment_GEN.json',dict(file=str(target),sha256=sha(target),
        scope='Fixed development10 and R-GEN only; same immutable AVX logging-only build, all ablation/brake switches off.'))
    save(OUT/'GEN/scope2_deployment.json',dict(qualified=True,registration_sha256=sha(source),deployment_sha256=sha(target),
        actor_manifest_sha256=sha(manifest),scene_manifest_sha256=sha(OUT/'GEN/final_manifest.json'),
        production_source_or_binary_changed=False,test_task_registered=False,task_window_started=False))
    print('GEN fixed development10/R-GEN bound to immutable scope2 F0L; no task started',flush=True)

if __name__=='__main__':run()
