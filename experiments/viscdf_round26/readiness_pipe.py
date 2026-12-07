"""One prearm CLI stream fix in the already-instrumented private launcher.

Immutable actor tree/binaries and membership predicate unchanged. No retries,
PATH/BASH_ENV transport, timer or controller changes.
"""
from round26_common import *

ANCHOR='''  if ! rosnode list | grep -q '^/probe_single_flight_gate$'; then
    echo "[ERROR] C5.9 probe_single_flight requested but node is missing"
    exit 1
  fi
'''
REPLACEMENT='''  if ! rosnode list | { if [[ "${CARE_READINESS_DRAIN_PIPE:-false}" == "true" ]]; then /usr/bin/grep '^/probe_single_flight_gate$' >/dev/null; else /usr/bin/grep -q '^/probe_single_flight_gate$'; fi; }; then
    echo "[ERROR] C5.9 probe_single_flight requested but node is missing"
    exit 1
  fi
  if [[ "${CARE_READINESS_DRAIN_PIPE:-false}" == "true" && -n "${CARE_READINESS_DRAIN_LOG:-}" ]]; then
    printf '{"contract":"read_only_prearm_probe_membership","pid":%d,"grep_exit":0}\\n' "${BASHPID}" >> "${CARE_READINESS_DRAIN_LOG}" || exit 2
  fi
'''

def instrument_shell(source):
    if source.count(ANCHOR)!=1:raise RuntimeError('Unknown native prearm membership boundary')
    changed=source.replace(ANCHOR,REPLACEMENT)
    if changed.replace(REPLACEMENT,ANCHOR)!=source:raise RuntimeError('Unexpected launcher change')
    return changed

def install(log_folder=None):
    if log_folder is None:raise RuntimeError('Actual window folder required')
    proof=json.loads((OUT/'checks/readiness_pipe.json').read_text())
    if not proof['passed']or proof['helper_sha256']!=sha(__file__)or not proof['sanitized_environment_integration_passed']:raise RuntimeError('Readiness fix lacks current isolated qualification')
    os.environ['CARE_READINESS_DRAIN_PIPE']='true'
    os.environ['CARE_READINESS_DRAIN_SHA256']=sha(__file__)
    os.environ['CARE_READINESS_DRAIN_LOG']=str(Path(log_folder)/'readiness_membership.jsonl')
