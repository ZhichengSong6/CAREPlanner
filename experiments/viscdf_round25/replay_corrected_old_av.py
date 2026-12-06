"""Replay corrected pending-history CF from each retained causal packet."""
import importlib.util,sys
from round25_common import *
from retain_old_av import project_original

def run(tag):
    original=R24/'CF_AV_corrected_M/CF'/tag/'result.json'
    packet=OUT/'retention/old_AV/current_retention'/tag
    if not(packet/'prepared.json').exists():raise RuntimeError('Prepare retained packet first')
    path=WORKTREE/'experiments/viscdf_round24/revise_av_cf.py';text=path.read_text()
    replacements={"revision=OUT/'CF_AV_corrected_M'":"revision=ROUND25_CONTEXT",
        "for file in sorted((OUT/'windows').glob('c634av*/result.json')):":"for file in [OUT/'windows'/ROUND25_TAG/'result.json']:",
        "inputs=OUT/'CF'/tag/'bag_inputs.npz'":"inputs=ROUND25_PACKET/'decoded_cf_inputs.npz'",
        "if len(rows)!=18:":"if len(rows)!=1:"}
    for a,b in replacements.items():
        if text.count(a)!=1:raise RuntimeError('Original corrected CF adapter changed '+a)
        text=text.replace(a,b)
    spec=importlib.util.spec_from_file_location('_round25_retained_corrected_CF',path);m=importlib.util.module_from_spec(spec)
    exec(compile(text,str(path),'exec'),m.__dict__)
    revision=OUT/'retention/old_AV/corrected_CF_replay'/tag
    m.ROUND25_CONTEXT=revision;m.ROUND25_TAG=tag;m.ROUND25_PACKET=packet
    m.run()
    got=json.loads((revision/'CF'/tag/'result.json').read_text());old=json.loads(original.read_text())
    # Compression containers can differ; every decoded input array was already
    # checked bitwise by preparation. Compare all historical output fields.
    got['input_array_sha256']=old['input_array_sha256']
    from current_retention import canonical
    identical=canonical(project_original(got,old))==canonical(old)
    proof=dict(tag=tag,passed=identical,original_sha256=sha(original),replayed_sha256=sha(revision/'CF'/tag/'result.json'),
        original_parameter_sha256=old['parameter_sha256'],retained_arrays_bitwise=True,compression_container_hash_excluded_only=True,
        reader_source_sha256=sha(path),executed_reader_sha256=hashlib.sha256(text.encode()).hexdigest())
    save(packet/'corrected_CF_replay.json',proof)
    if not identical:raise RuntimeError('Corrected CF retained replay differs')
    print('Corrected CF retained replay passed',tag,flush=True)

if __name__=='__main__':
    sys.path[:0]=[str(WORKTREE/'experiments/viscdf_round24'),str(WORKTREE/'experiments/viscdf_round23'),str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')]
    with allocation('Retained corrected AV CF replay'):run(sys.argv[1])
