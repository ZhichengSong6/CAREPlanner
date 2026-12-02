import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from round17_fingerprint import compare_frozen,logical


class Fingerprints(unittest.TestCase):
    def test_outer_runner_path_is_stable_across_window_directories(self):
        a=Path('/tmp/trial_a/baseline/fixed/runtime')
        b=Path('/tmp/trial_b/baseline/fixed/runtime')
        self.assertEqual(logical(a.parents[2]/'baseline/run_full48.py',a),
                         logical(b.parents[2]/'baseline/run_full48.py',b))
        self.assertEqual(logical(a/'scripts/probe.py',a),'runtime/scripts/probe.py')

    def test_changed_and_unregistered_loaded_code_are_vetoed(self):
        self.assertEqual(compare_frozen({'a':'1'},{'a':'1'}),[])
        self.assertEqual(compare_frozen({'a':'1'},{'a':'2'})[0]['reason'],'changed_loaded_bytes')
        self.assertEqual(compare_frozen({'a':'1'},{'b':'1'})[0]['reason'],'unregistered_loaded_file')

    def test_observer_keeps_decision_stdout_and_records_imported_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=Path(__file__).with_name('round17_module_trace.py')
            shutil.copy2(source,root/'sitecustomize.py')
            (root/'probe.py').write_text('decision = [1, 3, 5]\n')
            commands=[]
            for state in ('false','true'):
                folder=root/state
                env=dict(os.environ,PYTHONPATH=str(root),CARE_LOADED_CODE_TRACE=state,
                         CARE_LOADED_MODULE_DIRECTORY=str(folder))
                p=subprocess.run([sys.executable,'-B','-c','import probe; print(probe.decision)'],
                                 env=env,cwd=root,check=True,capture_output=True)
                commands.append(p.stdout)
                if state=='true':
                    manifests=[json.loads(p.read_bytes()) for p in folder.glob('*.json')]
                    self.assertTrue(manifests)
                    expected=hashlib.sha256((root/'probe.py').read_bytes()).hexdigest()
                    self.assertTrue(any(x['modules'].get('probe',{}).get('sha256')==expected for x in manifests))
                else:self.assertFalse(folder.exists())
            self.assertEqual(commands[0],commands[1])


if __name__=='__main__':unittest.main()
