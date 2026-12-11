"""Draft the additive gain-only overlay, preserving every frozen runtime."""
import difflib
from common33 import HERE, OUT, TMP, save, sha
from etp_replay import V13


def change(text, old, new):
    if text.count(old)!=1:
        raise RuntimeError('Expected original call-site identity')
    return text.replace(old,new,1)


def prepare():
    output=TMP/'EtP14_gain_overlay'
    output.mkdir(parents=True,exist_ok=True)
    gain=HERE/'etp_batch_gain.py'
    new_gain=output/gain.name
    contents=gain.read_text()
    contents='import numpy as np\n'+contents[contents.index('def native_bulk_labels'):]
    new_gain.write_text(contents)
    before=(V13/'etp_mesh.cpp').read_text()
    after=before+'\n'+(HERE/'etp_batch_ray.inc').read_text()
    (output/'etp_mesh.cpp').write_text(after)
    file=(V13/'etp_oracle_gain.py').read_text()
    (output/'etp_oracle_gain.py').write_text(change(file,'    def labels(self,q,points):', '''    def prepare_batch(self, candidates, points):
        from etp_batch_gain import native_bulk_labels
        started = time.perf_counter()
        labels = native_bulk_labels(self, candidates, points)
        elapsed = time.perf_counter() - started
        self._batch_result = {tuple(q): label for q, label in zip(candidates, labels)}
        self._batch_points = points
        return elapsed

    def labels(self,q,points):
        if getattr(self, '_batch_points', None) is points and tuple(q) in self._batch_result:
            return self._batch_result[tuple(q)]
        return self._single_labels(q, points)

    def _single_labels(self,q,points):'''))
    actor=(V13/'etp_native_adapter.py').read_text()
    (output/'etp_native_adapter.py').write_text(change(actor,
        '            self.policy.check_cancel=self.check_cancel', '''            self.policy.check_cancel=self.check_cancel
            self.policy.prepare_gain_batch=self.prepare_gain_batch'''))
    actor=(output/'etp_native_adapter.py').read_text()
    (output/'etp_native_adapter.py').write_text(change(actor,'        def filter(self,q):','''        def prepare_gain_batch(self, candidates):
            self.check_cancel()
            self.ray_wall_s += self.gain.prepare_batch(candidates, self.unknown)

        def filter(self,q):'''))
    policy=(V13/'etp_policy.py').read_text()
    (output/'etp_policy.py').write_text(change(policy,
        '            for index,pose in enumerate(self.rng.uniform(self.limits[:,0],self.limits[:,1],size=(size,7))):',
        '''            poses = self.rng.uniform(self.limits[:,0],self.limits[:,1],size=(size,7))
            prepare_gain = getattr(self, 'prepare_gain_batch', None)
            if prepare_gain is not None:
                prepare_gain(poses)
            for index,pose in enumerate(poses):'''))
    rows=[]
    for p in sorted(output.iterdir()):
        old=V13/p.name
        a=old.read_text().splitlines(keepends=True) if old.exists() else []
        b=p.read_text().splitlines(keepends=True)
        diff=''.join(difflib.unified_diff(a,b,fromfile=p.name+'.v13',tofile=p.name+'.v14'))
        rows.append(dict(file=p.name,prior_sha256=sha(old) if old.exists() else None,
                         overlay_sha256=sha(p),diff=diff))
    save(OUT/'ETP/v14_draft_gain_only.json',dict(files=rows, installed=False,
         name='EtP v14 draft', change='Gain-only bulk staging and O3 execution; no deployment or qualified fingerprint.'))
    print('ETP_GAIN_OVERLAY_FROZEN',len(rows),flush=True)


if __name__=='__main__':
    prepare()
