"""Resolve stable route return IDs to their source guards and actual subscribers."""
import ast,json
from pathlib import Path
from run_round8_regression import STUDY,load,save


def report(root,checkout):
    catalog={}
    for name in ('live_tof_route','measured_task_route','paired_view'):
        file=checkout/'src/care_visibility_cdf/scripts'/(name+'.py');source=file.read_text()
        def visit(node,guards):
            if isinstance(node,ast.If):
                text=ast.get_source_segment(source,node.test)
                for child in node.body:visit(child,guards+[text])
                for child in node.orelse:visit(child,guards+['NOT ('+text+')'])
                return
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='route_empty':
                reason=node.args[1].value
                catalog[reason]=dict(file=str(file.relative_to(checkout)),line=node.lineno,guards=guards,
                    return_value=ast.get_source_segment(source,node.args[2]) if len(node.args)>2 else 'None')
            for child in ast.iter_child_nodes(node):visit(child,guards)
        visit(ast.parse(source),[])
    directory=root/STUDY/'612_round13';save(directory/'route_return_catalog.json',catalog)
    graph=[]
    for file in sorted((directory/'c/timing').glob('*/ros_topics_before.json')):
        observation=load(file)
        matches={topic:nodes for topic,nodes in observation['subscribers'].items()
            if 'tof' in topic or ('sensor' in topic and ('point' in topic or 'depth' in topic))}
        graph.append(dict(tag=file.parent.name,source=str(file),subscribers=matches))
    save(directory/'ray_consumers_observed.json',graph)
    print(json.dumps(dict(return_points=len(catalog),observed_graphs=len(graph))))


if __name__=='__main__':
    import sys;report(Path(sys.argv[1]),Path(__file__).resolve().parents[2])
