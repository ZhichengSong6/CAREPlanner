import json,tempfile,unittest
from pathlib import Path
from zipfile import ZipFile
from round17_protocol import stage,sha
from round17_raw_set import convert


class RawSet(unittest.TestCase):
    def prepare(self,root,mismatch=False):
        tag='c627fixture';runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';runtime.mkdir(parents=True)
        source=runtime/('original_live_'+tag+'.zip')
        with ZipFile(source,'w') as z:z.writestr('run/geometry_observations.bag',b'native raw bytes')
        dest=stage(root)/'retained'/tag;dest.mkdir(parents=True);old=dest/'minimal_raw.zip'
        with ZipFile(old,'w') as z:
            z.writestr('run/geometry_observations.bag',b'different' if mismatch else b'native raw bytes')
            z.writestr('maps.json',b'{"retained":true}')
        manifest=dict(source_archive_sha256=sha(source),minimal_raw_zip_sha256=sha(old))
        (dest/'manifest.json').write_text(json.dumps(manifest));return source,dest,old

    def test_only_duplicate_members_removed_unique_native_kept(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source,dest,old=self.prepare(root);native_sha=sha(source)
            convert(root)
            with ZipFile(old) as z:self.assertEqual(z.namelist(),['maps.json']);self.assertEqual(z.read('maps.json'),b'{"retained":true}')
            self.assertEqual(native_sha,sha(source));self.assertEqual(source.stat().st_ino,(dest/'native_original.zip').stat().st_ino)
            self.assertFalse(json.loads((dest/'manifest.json').read_text())['logical_raw_data_deleted'])

    def test_mismatch_never_replaces_previous_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source,dest,old=self.prepare(root,True);before=sha(old)
            with self.assertRaises(ValueError):convert(root)
            self.assertEqual(before,sha(old))

if __name__=='__main__':unittest.main()
