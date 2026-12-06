"""Exact maximum-only acceleration of the registered read-only diagnostic.

The material/pose sample sets, eight-pose witnesses and fitted statistics stay
the same. For a support point, its corresponding point on any real predicted
pose is an available nearest-neighbour candidate. The already computed whole
primitive displacement therefore bounds that support's distance to the cloud.
Once that bound is below an evaluated maximum, the configuration cannot change
the maximum. No approximate nearest neighbours or coarser material sets.
"""
import sys
import numpy as np
from scipy.spatial import cKDTree
from round25_common import *
import brake_swept_diagnostic as m

def maximum(tree,points,upper):
    """Only queried entries are populated; ONLY result.max() is meaningful.

    The canonical caller exports per-trial maxima, never this working array
    or per-configuration percentiles. Skipped configurations cannot exceed
    an already computed maximum by the witness proof below.
    """
    upper=np.asarray(upper)
    if not np.isfinite(upper).all()or np.any(upper<0.)or not np.isfinite(points).all():raise RuntimeError('Invalid exact-maximum pruning domain')
    upper=np.nextafter(upper+1e-12,np.inf)
    pending=np.argsort(-upper,kind='stable');best=0.;result=np.zeros(len(points));queried=0
    while len(pending):
        pending=pending[upper[pending]>best]
        if not len(pending):break
        chosen=pending[:8];pending=pending[8:]
        d,_=tree.query(points[chosen].reshape(-1,3),k=1,eps=0.)
        values=d.reshape(len(chosen),points.shape[1]).max(axis=1)
        if np.any(values>upper[chosen]+1e-12):raise RuntimeError('Nearest-cloud pruning witness is not an upper bound')
        result[chosen]=values;best=max(best,float(values.max()));queried+=len(chosen)
    return result,queried

def fast_swept(actual,frames,q21,aligned,qfamily):
    p21=m.ORACLE.transforms(q21);pfamily=m.ORACLE.transforms(qfamily)
    sampled=np.zeros((len(actual),7,2));solid=np.zeros_like(sampled);joint=np.zeros(7)
    real21={tuple(q)for q in q21};realunion={tuple(q)for q in qfamily}
    for j,link in enumerate(LINKS):
        scale=m.LEVER[j];k21=min(8,len(q21));kf=min(8,len(qfamily))
        _,i=cKDTree(q21*scale).query(actual*scale,k=k21,eps=0.)
        i=np.asarray(i).reshape(len(actual),k21);near21=q21[i]
        poses=np.concatenate((near21,aligned[:,None,:]),axis=1)
        solid[:,j,0],chosen21=m.link_witness_error(link,actual,frames,poses)
        _,i=cKDTree(qfamily*scale).query(actual*scale,k=kf,eps=0.)
        i=np.asarray(i).reshape(len(actual),kf);nearunion=qfamily[i]
        poses=np.concatenate((nearunion,poses),axis=1)
        solid[:,j,1],selected=m.link_witness_error(link,actual,frames,poses)
        joint=np.maximum(joint,abs(actual-selected).max(axis=0))
        # Interpolated corresponding-time poses need not belong to the finite
        # cloud. In that case use the original global-lever bound to a real
        # sampled pose, never the interpolated witness, for pruning.
        fallback21=(abs(actual[:,None,:]-near21)*scale).sum(axis=2).min(axis=1)
        fallbackunion=np.minimum(fallback21,(abs(actual[:,None,:]-nearunion)*scale).sum(axis=2).min(axis=1))
        upper21=np.where([tuple(q)in real21 for q in chosen21],solid[:,j,0],fallback21)
        upperunion=np.where([tuple(q)in realunion for q in selected],solid[:,j,1],fallbackunion)
        points=np.vstack([p['points']for p in m.PARTS if p['link']==link]);truth=m.world(frames[link],points)
        for family,pred,upper in((0,p21,upper21),(1,pfamily,upperunion)):
            cloud=m.world(pred[link],points).reshape(-1,3)
            # Tree partitioning changes work only; eps0 distances are exact
            # on the identical immutable point set and verified below.
            tree=cKDTree(cloud,leafsize=32,balanced_tree=False,compact_nodes=False)
            sampled[:,j,family],_=maximum(tree,truth,upper)
            del tree,cloud
    if np.any(sampled[:,:,1].max(axis=0)>sampled[:,:,0].max(axis=0)+1e-12)or np.any(solid[:,:,1]>solid[:,:,0]+1e-12):
        raise RuntimeError('Exact delay-family maximum does not contain21ms')
    return sampled,solid,joint

def install():
    m.swept=fast_swept;original=m.save
    def write(path,value):
        if isinstance(value,dict)and 'trial_max_error_m'in value:
            value=dict(value,execution_sha256=sha(__file__),exact_maximum_pruning=True)
        elif isinstance(value,dict)and 'registration_sha256'in value:
            value=dict(value,execution_source_sha256=sha(__file__),execution_equivalence_sha256=sha(OUT/'TB_D2/execution_equivalence.json'))
        return original(path,value)
    m.save=write

def check():
    registration=json.loads((OUT/'TB_D2/registration.json').read_text())
    if sha(m.__file__)!=registration['source_sha256']:raise RuntimeError('Canonical diagnostic definition changed')
    root=TMP/'TB_D2_equivalence';root.mkdir(exist_ok=True)
    if not(root/'TB3').exists():(root/'TB3').symlink_to(OUT/'TB3',target_is_directory=True)
    m.OUT=root;m.DELAYS=registration['latencies_ns'];install()
    rows=m.group([i for i in m.dd.entries()if i['id']in('V4_0452','boundary_0197')]);checks=[]
    for row in rows:
        old=json.loads((OUT/'TB_D2/trials'/(row['id']+'.json')).read_text())
        difference=float(abs(np.asarray(row['trial_max_error_m'])-np.asarray(old['trial_max_error_m'])).max())
        joint=float(abs(np.asarray(row['joint_common_sweep_witness_error_rad'])-np.asarray(old['joint_common_sweep_witness_error_rad'])).max())
        if difference>1e-14 or joint!=0.:raise RuntimeError('Exact diagnostic execution differs from canonical sample/witness statistics')
        checks.append(dict(id=row['id'],maximum_distance_difference_m=difference,joint_witness_difference_rad=joint,original_wall_s=old['wall_s'],equivalent_wall_s=row['wall_s']))
    m.OUT=OUT
    save(OUT/'TB_D2/execution_equivalence.json',dict(passed=True,rows=checks,source_sha256=sha(__file__),canonical_source_sha256=sha(m.__file__),
        metric_registration_sha256=sha(OUT/'TB_D2/registration.json'),proof='For each actual material support, the identical local support on a real predicted pose belongs to the finite cloud. Its whole-body affine displacement bound (or original global-lever bound) is therefore a nearest-distance upper bound. Discard a configuration only when this outward-padded upper bound is <= an already exactly evaluated maximum. All remaining queries use eps0 on the original full cloud. No material/trajectory sample or final maximum is approximated.',pruning_roundoff_pad_m=1e-12,models_modified=False,new_physical_trials=0))
    print('Exact stop-sweep maximum pruning equivalence PASS',checks,flush=True)

def run():
    proof=json.loads((OUT/'TB_D2/execution_equivalence.json').read_text())
    if not proof['passed']or proof['source_sha256']!=sha(__file__)or proof['canonical_source_sha256']!=sha(m.__file__):raise RuntimeError('Current execution equivalence proof missing')
    for file in(OUT/'TB_D2/trials').glob('*.json'):
        row=json.loads(file.read_text())
        if row.get('execution_sha256',sha(__file__))!=sha(__file__):raise RuntimeError('Cached equivalent execution source changed')
        if 'execution_sha256'not in row and row['id']not in('V4_0452','boundary_0197'):raise RuntimeError('Unexpected unregistered legacy execution')
    install();m.run()

if __name__=='__main__':
    with allocation('Round25 exact equivalent read-only stop-sweep diagnostics'):
        check()if '--check'in sys.argv else run()
