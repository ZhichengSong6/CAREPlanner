"""Reduce passive recording fan-out on a private deployment without changing a measured topic."""
import os
from pathlib import Path


def cpu_partition(sys_cpu=Path('/sys/devices/system/cpu'), allowed=None, dedicated_cores=3):
    allowed = set(os.sched_getaffinity(0) if allowed is None else allowed)
    siblings = {}
    for cpu in sorted(allowed):
        data = sys_cpu / ('cpu%d' % cpu) / 'topology'
        identity = tuple((data / key).read_text().strip() for key in ('physical_package_id', 'core_id'))
        siblings.setdefault(identity, []).append(cpu)
    performance = [values for values in siblings.values() if len(values) > 1]
    if not 2 <= dedicated_cores <= 5:
        raise ValueError("Reserve between two and five whole physical cores for Gazebo")
    if len(performance) < dedicated_cores+2:
        return None
    dedicated = sorted(cpu for group in performance[-dedicated_cores:] for cpu in group)
    return dict(gazebo=dedicated, other=sorted(allowed-set(dedicated)))


def patch_recorder_load(source, partition=None, isolate=False):
    """Collect all original topic/path pairs and subscribe through four real TCPROS nodes."""
    if 'round11_csv_manifest' in source:
        return source

    def once(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Unexpected number of occurrences of ' + old[:80])
        source = source.replace(old, new)

    begin = source.index('record_topic() {')
    end = source.index('\n}', begin) + 2
    original = source[begin:end]
    if 'exec rostopic echo -p' not in original or 'REC_NAMES+=' not in original:
        raise ValueError('Unknown standard CSV recorder')
    once(original, '''round11_csv_manifest="${OUT}/round11_csv_topics.tsv"
: > "${round11_csv_manifest}"
record_topic() {
  printf '%s\\t%s\\n' "$1" "$2" >> "${round11_csv_manifest}"
}''')
    marker = 'if [[ "${CARE_MEASURED_PATH_REQUIRED:-}" == "true" ]]; then'
    legacy = marker not in source and 'rosbag record --lz4 --buffsize=256' in source
    if legacy:
        marker = "# Full geometry evidence, including the original pre-retiming query."
    once(marker, '''for shard in 0 1 2 3; do
  setsid /usr/bin/python3 -B "${REPO}/scripts/phase_e_grouped_csv.py" "${round11_csv_manifest}" "${shard}" 4 "${CARE_WINDOW_CLOCK_DIRECTORY}" > "${LOG}/csv_shard_${shard}.log" 2>&1 &
  REC_PIDS+=("$!")
  REC_NAMES+=("/phase_e_record_csv_${shard}")
done
''' + marker)
    bag = 'rosbag record --lz4 --buffsize=2048' if legacy else 'rosbag record --buffsize=2048'
    once('rosbag record --lz4 --buffsize=256' if legacy else 'rosbag record --bz2 --buffsize=512', bag)
    if partition:
        def ids(name):
            return ','.join(map(str, partition[name]))
        # The scientific launcher checks its full original CPU mask before binding a
        # pinned GCDF client. Keep every production node on its original policy.
        once('setsid /usr/bin/python3 -B "${REPO}/scripts/phase_e_grouped_csv.py"',
             'setsid taskset -c ' + ids('other') + ' /usr/bin/python3 -B "${REPO}/scripts/phase_e_grouped_csv.py"')
        once("exec " + bag, "exec taskset -c " + ids('other') + " " + bag)
        if isolate:
            # These two audited model roles test their original 20-core mask before
            # internally pinning the GCDF client. Restore it at their unchanged entry.
            all_cpus=','.join(map(str,sorted(partition['gazebo']+partition['other'])))
            marker='REC_PIDS=()\nREC_NAMES=()'
            once(marker, 'taskset -pc '+ids('other')+' "$$" > "${LOG}/data_cpu_affinity.log"\n'+marker)
            model='exec /usr/bin/python3 -B scripts/deployment_launch.py --role cpu'
            if not legacy or model in source:
                once(model,'exec taskset -c '+all_cpus+' '+model[len('exec '):])
        once('setsid roslaunch arm_description gazebo_velocity_control.launch',
             'setsid taskset -c ' + ids('gazebo') + ' roslaunch arm_description gazebo_velocity_control.launch')
    return source

def preserve_model_mask(xml,partition):
    from xml.etree import ElementTree as ET
    import re
    mask=','.join(map(str,sorted(partition['gazebo']+partition['other'])))
    expression=r'(launch-prefix=")(/usr/bin/python3 -B [^"]+/deployment_launch\.py --role client --")'
    xml,matched=re.subn(
        expression,lambda m:m[1]+'taskset -c '+mask+' '+m[2],xml)
    if not matched or not isinstance(ET.fromstring(xml),ET.Element):
        raise ValueError('Missing native CPU-affinity invariant on the audited model entry')
    return xml
