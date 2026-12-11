"""Explicit missing UNKNOWN target in a fully observed diagnostic grid."""
import importlib
from pathlib import Path


def instrument(module_name, changes):
    module=importlib.import_module(module_name)
    file=Path(module.__file__)
    code=file.read_text()
    for old,new in changes:
        if code.count(old)!=1:
            raise RuntimeError('Unexpected inherited recorder format '+module_name)
        code=code.replace(old,new,1)
    exec(compile(code,str(file),'exec'),module.__dict__)


def enable():
    instrument('window_score', [
       ("        if lib.wg_batch(", """        active_grid=grids[index[left]][2].copy()
        active_grid[ids]=1
        if row.get('known_map_diagnostic') and bool(np.all(active_grid)):
            distance[left:right]=np.inf
            cells[left:right]=-1
            links[left:right]=-1
        elif lib.wg_batch("""),
       ("    worst=int(np.argmin(distance));dmin=max(0.,float(distance[worst]));contact=int(np.count_nonzero(phy['contacts']))",
        """    worst=int(np.argmin(distance))
    no_unknown=bool(row.get('known_map_diagnostic') and np.isposinf(distance).all() and np.all(cells==-1))
    dmin=None if no_unknown else max(0.,float(distance[worst]))
    contact=int(np.count_nonzero(phy['contacts']))"""),
       ("    point=np.array([-.95,-.95,0.])+np.array(np.unravel_index(cells[worst],(38,38,23)))*.05",
        "    point=None if no_unknown else np.array([-.95,-.95,0.])+np.array(np.unravel_index(cells[worst],(38,38,23)))*.05"),
       ("d_min_m=dmin,raw_min_signed_m=float(distance[worst]),penetration_upper_mm=25-1000*dmin/np.sqrt(3),",
        "d_min_m=dmin,unknown_evidence_empty=no_unknown,raw_min_signed_m=None if no_unknown else float(distance[worst]),penetration_upper_mm=None if no_unknown else 25-1000*dmin/np.sqrt(3),"),
       ("        worst=dict(sim_ns=int(times[worst]),link=LINKS[int(links[worst])],cell=int(cells[worst]),point_m=point.tolist()),",
        "        worst=None if no_unknown else dict(sim_ns=int(times[worst]),link=LINKS[int(links[worst])],cell=int(cells[worst]),point_m=point.tolist()),"),
       ("        safety_pass=dmin>=.005 and contact==0 and after==0 and producer['passed'],",
        "        safety_pass=(no_unknown or dmin>=.005) and contact==0 and after==0 and producer['passed'],"),
       ("'dmin_mm',dmin*1000","'dmin_mm',None if no_unknown else dmin*1000"),
    ])
    instrument('paper_bundle', [
       ("            dmin=max(0.,float(distance['distance_signed_m'].min()))",
        """            empty=bool(expected.get('unknown_evidence_empty') and
                       np.isposinf(distance['distance_signed_m']).all() and np.all(distance['cell']==-1))
            dmin=None if empty else max(0.,float(distance['distance_signed_m'].min()))"""),
       ("penetration_upper_mm=25-1000*dmin/np.sqrt(3)","penetration_upper_mm=None if empty else 25-1000*dmin/np.sqrt(3)"),
    ])
    instrument('qualify_records', [
       ("        columns[name]=good",
        """        if name in ('d_min_m','penetration_upper_mm') and value is None:
            mode_row=registry['rows'][prepared['index']]
            good=bool(mode_row.get('known_map_diagnostic') and result.get('unknown_evidence_empty'))
        columns[name]=good"""),
    ])
    instrument('attribution29',[
       ("d_min_mm=result['d_min_m']*1000","d_min_mm=None if result['d_min_m'] is None else result['d_min_m']*1000"),
    ])
