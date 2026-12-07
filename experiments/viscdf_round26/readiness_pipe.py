"""Drain one finite prearm node-list query; never change a native actor file.

With pipefail, grep -q can close rosnode's stdout before its final newline.
ROS catches that BrokenPipeError as socket.error and reports a network error.
Only the exact existing probe-node membership query is intercepted. There is
no retry, fabricated node, delayed safety timer, or relaxed Boolean predicate.
"""
from round26_common import *

WRAPPER='''#!/bin/bash
if [[ ${CARE_READINESS_DRAIN_PIPE:-false} == true && $# == 2 && $1 == -q && $2 == '^/probe_single_flight_gate$' ]]; then
    if /usr/bin/grep "$2" >/dev/null; then readiness_rc=0; else readiness_rc=$?; fi
    if [[ -n ${CARE_READINESS_DRAIN_LOG:-} ]]; then
        printf '{"contract":"read_only_prearm_probe_membership","pid":%d,"grep_exit":%d}\n' "$$" "${readiness_rc}" >> "${CARE_READINESS_DRAIN_LOG}" || exit 2
    fi
    exit "${readiness_rc}"
fi
exec /usr/bin/grep "$@"
'''

HOOK='''# Read-only finite prearm membership adapter; survives Catkin PATH rollback.
grep() {
    if [[ ${CARE_READINESS_DRAIN_PIPE:-false} == true && $# == 2 && $1 == -q && $2 == '^/probe_single_flight_gate$' ]]; then
        "${CARE_READINESS_DRAIN_EXECUTABLE:?}" "$@"
    else
        /usr/bin/grep "$@"
    fi
}
'''

def install(log_folder=None):
    expected=hashlib.sha256(WRAPPER.encode()).hexdigest()
    hook_hash=hashlib.sha256(HOOK.encode()).hexdigest()
    if log_folder is not None:
        proof=json.loads((OUT/'checks/readiness_pipe.json').read_text())
        if not proof['passed']or proof['shim_sha256']!=expected or proof['helper_sha256']!=sha(__file__)or proof['hook_sha256']!=hook_hash or not proof['catkin_environment_integration_passed']:raise RuntimeError('Readiness adapter lacks current isolated qualification')
    identity=hashlib.sha256((WRAPPER+'\0'+HOOK).encode()).hexdigest()
    directory=TMP/'readiness-bin'/identity;directory.mkdir(parents=True,exist_ok=True)
    target=directory/'grep'
    if target.exists():
        if sha(target)!=expected:raise RuntimeError('Readiness adapter changed')
    else:
        temporary=target.with_suffix('.new');temporary.write_text(WRAPPER);temporary.chmod(0o755);os.replace(temporary,target)
    hook=directory/'shell_env.bash'
    if hook.exists():
        if sha(hook)!=hook_hash:raise RuntimeError('Immutable shell hook changed')
    else:hook.write_text(HOOK)
    previous=os.environ.get('BASH_ENV')
    if previous and previous!=str(hook):raise RuntimeError('Do not overwrite an unrelated shell initialization hook')
    os.environ['BASH_ENV']=str(hook)
    os.environ['CARE_READINESS_DRAIN_EXECUTABLE']=str(target)
    os.environ['CARE_READINESS_DRAIN_PIPE']='true'
    os.environ['CARE_READINESS_DRAIN_SHA256']=expected
    if log_folder is not None:os.environ['CARE_READINESS_DRAIN_LOG']=str(Path(log_folder)/'readiness_membership.jsonl')
    else:os.environ.pop('CARE_READINESS_DRAIN_LOG',None)
    return target
