"""Opt-in staging of the real Header recovery publisher, without changing historical runs."""
import argparse,ast,copy,os,shutil
from pathlib import Path
from round11_sources import copy_tree
from run_round8_regression import STUDY,load,save,digest

FILES=('src/egocentric_arm_planner/scripts/request_invariant_node.py',
       'src/egocentric_arm_planner/scripts/request_invariant.py')


def check_source(text):
    tree=ast.parse(text);matches=[]
    for n in ast.walk(tree):
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='request' for t in n.targets):
            call=n.value
            if not isinstance(call,ast.Call) or len(call.args)<2:continue
            topic,kind=call.args[:2]
            if not isinstance(topic,ast.IfExp) or not isinstance(kind,ast.IfExp):continue
            if ast.dump(topic.test)!=ast.dump(kind.test):continue
            if (isinstance(kind.body,ast.Name) and kind.body.id=='Header' and isinstance(kind.orelse,ast.Name) and kind.orelse.id=='Bool'
                and isinstance(topic.body,ast.BinOp) and isinstance(topic.body.right,ast.Constant) and topic.body.right.value=='/invariant'):
                matches.append(n.lineno)
    if len(matches)!=1:raise ValueError('Recovery enabled but source has no unique Header /invariant publisher')
    return matches[0]


def stage(root,enabled=False):
    if not enabled:return dict(enabled=False,changes=[])
    out=root/STUDY/'612_round15/q2r';original=load(root/STUDY/'612_round14/c/native_g.json')
    source=Path(original['source_tree']);target=root/'.runtime_tmp/c625_sources/request_transport';record=out/'candidate_native.json'
    if record.exists():return load(record)
    copy_tree(source,target);manifest=load(source/'round3_sources.json');native=copy.deepcopy(original)
    for rel in FILES:
        path=Path(__file__).resolve().parents[2]/rel
        if rel==FILES[0]:line=check_source(path.read_text())
        shutil.copy2(path,target/rel);sha=digest(target/rel);native['changed_sources'][rel]=sha;manifest['files'][rel]=sha
    save(target/'round3_sources.json',manifest);native.update(source_tree=str(target),pipeline='G2_request_transport_candidate')
    save(record,native);receipt=dict(enabled=True,native_record=str(record),source_tree=str(target),publisher_line=line,
        expected_topic='/care_planner/local_planner/replan_request/invariant',expected_type='std_msgs/Header',
        changes={p:digest(target/p) for p in FILES},online_used=False,
        validation='Deployment source and type repaired. Existing fixed-state history cannot establish the counterfactual duration until an owned planner response is replayed or measured.')
    save(out/'transport_fix.json',receipt);return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args()
    print(stage(a.workspace,os.getenv('CARE_REQUEST_TRANSPORT_FIX')=='true'),flush=True)
