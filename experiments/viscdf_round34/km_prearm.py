"""Verify the original prior and the additional known-map initialization separately."""

import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys


def validate(cells, truth, prior_summary):
    import numpy as np
    fields = dict(field.split('=', 1) for field in prior_summary.split())
    if (fields.get('ready') != '1' or fields.get('updated_cells') != '1227' or
            fields.get('skipped_samples') != '0' or int(fields.get('transformed_samples', '0')) <= 0):
        raise RuntimeError('Known-map diagnostic lacks a valid independent 1,227-cell prior receipt')
    if (cells.size != 33212 or truth.shape != (33212,) or
            not np.isin(truth, [1, 2]).all() or not np.array_equal(cells.reshape(-1), truth)):
        raise RuntimeError('Published known map differs from its full registered lattice')
    return dict(prior_cells=1227,free=int(np.count_nonzero(truth==1)),
                occupied=int(np.count_nonzero(truth==2)),unknown=0)


def verify_live(cells, folder, stamp_ns):
    import numpy as np
    import rospy
    from std_msgs.msg import String
    from round26_common import OUT, sha, save
    import json

    expected=folder/'KM_expected.json'
    grid=folder/'km_initial_lattice.bin'
    manifest=OUT/'c/native_F0L_KM.json'
    if folder.parent!=OUT/'windows' or not folder.name.startswith(('c642r34rhk','c642r34km')):
        raise RuntimeError('Wrong diagnostic window identity')
    if (Path(os.environ['CARE_R34_KM_GRID'])!=grid or
            Path(os.environ['CARE_ROUND11_NATIVE_BUILD'])!=manifest):
        raise RuntimeError('Wrong known-map build or input')
    identity=json.loads(expected.read_text())
    prepared=json.loads((folder/'prepared.json').read_text())
    if sha(manifest)!=prepared['native_manifest_sha256'] or sha(grid)!=identity['grid_sha256']:
        raise RuntimeError('Known-map fixture fingerprint changed')
    summary=rospy.wait_for_message('/initial_body_prior_initializer/summary',String,timeout=2).data
    result=validate(cells,np.fromfile(grid,np.uint8),summary)
    if any(result[key]!=identity[key] for key in ('free','occupied','unknown')):
        raise RuntimeError('Known-map diagnostic counts differ from the registration')
    save(folder/'KM_live_init.json',dict(result,grid_stamp_ns=stamp_ns,exact_grid_match=True,
         prior_summary=summary,seed_sha256=identity['grid_sha256'],native_manifest_sha256=sha(manifest)))
    return result['prior_cells']


class KnownMapPrearm(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Adapt one auxiliary assertion only in the known-map subprocesses."""

    def __init__(self, original):
        self.original=original

    def find_spec(self, fullname, path=None, target=None):
        if fullname=='round22_prearm':
            return importlib.util.spec_from_file_location(fullname,self.original,loader=self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        original=self.original.read_text()
        check="    if count!=1227:raise RuntimeError('Diagnostic prior not exactly1227: '+str(count))"
        if original.count(check)!=1:
            raise RuntimeError('Unexpected original prearm assertion')
        revised=original.replace(check, "    count=_round34_verify(cells,folder(),_grid.header.stamp.to_nsec())",1)
        module.__dict__['_round34_verify']=verify_live
        exec(compile(revised,str(self.original),'exec'),module.__dict__)


def install(original):
    sys.meta_path.insert(0,KnownMapPrearm(original))
