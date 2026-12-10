import tempfile
import unittest
import sys
import types
from unittest.mock import patch
from pathlib import Path
from common32 import sha,save
from share_images32 import replace_copy,same_static_file,closed


class ImageTests(unittest.TestCase):
    def test_two_copies_one_store_byte_identity_and_repeat_guard(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);a=root/'a';b=root/'b';target=root/'image'
            for p in (a,b,target):p.write_bytes(b'fixed actor bytes')
            expected=sha(a);self.assertTrue(same_static_file(a,target))
            replace_copy(a,target,expected,root);replace_copy(b,target,expected,root)
            self.assertTrue(a.is_symlink());self.assertTrue(b.is_symlink())
            self.assertEqual(sha(a),expected);self.assertEqual(replace_copy(a,target,expected,root),0)
    def test_variant_and_external_alias_never_remove_original(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);source=root/'source';target=root/'image'
            source.write_bytes(b'original');target.write_bytes(b'variant')
            with self.assertRaises(RuntimeError):replace_copy(source,target,sha(source),root)
            self.assertEqual(source.read_bytes(),b'original')
            with self.assertRaises(RuntimeError):replace_copy(source,Path('/etc/passwd'),sha(source),root)
            self.assertFalse(source.is_symlink())
    def test_actual_old_closed_receipt_shapes(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d)
            save(root/'launch_return.json',{'classification':{'ended':True}})
            self.assertTrue(closed(root));(root/'launch_return.json').unlink()
            save(root/'smoke_result.json',{'qualified':True,'checks':{'child_completed':True}})
            self.assertTrue(closed(root))
            save(root/'smoke_result.json',{'qualified':False,'checks':{'child_completed':True}})
            self.assertFalse(closed(root))

    def test_new_window_shares_only_exact_static_matches(self):
        import share_images32 as module
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'output';images=root/'images';tag='c642test'
            private=root/'.runtime_tmp'/tag;runtime=private/'baseline/fixed/runtime'
            store=images/'build';folder=out/'windows'/tag
            for base in (runtime,store):
                (base/'src').mkdir(parents=True)
                (base/'src/actor.py').write_bytes(b'same')
                (base/'src/variant.py').write_bytes(b'original')
            (runtime/'src/variant.py').write_bytes(b'window variant')
            (runtime/'outputs').mkdir();raw=runtime/'outputs/raw.bin';raw.write_bytes(b'raw evidence')
            rows={}
            for p in (store/'src').glob('*.py'):
                rows[p.relative_to(store).as_posix()]=dict(sha256=sha(p))
            save(store/'image_manifest.json',dict(build='build',files=rows))
            save(folder/'prepared.json',dict(folder=str(private),native_manifest_sha256='build'))
            save(folder/'launch_return.json',dict(classification=dict(ended=True)))
            before=sha(folder/'prepared.json')
            with patch.object(module,'ROOT',root),patch.object(module,'OUT',out), \
                 patch.object(module,'IMAGES',images), \
                 patch.dict(sys.modules,{'host_control':types.SimpleNamespace(gz_processes=lambda:[])}):
                result=module.share_new(tag)
                self.assertEqual(result['matched_files'],1)
                self.assertEqual(result['private_variants_retained'],1)
                self.assertEqual(module.share_new(tag),result)
            self.assertTrue((runtime/'src/actor.py').is_symlink())
            self.assertFalse((runtime/'src/variant.py').is_symlink())
            self.assertEqual(raw.read_bytes(),b'raw evidence')
            self.assertEqual(sha(folder/'prepared.json'),before)


if __name__=='__main__':unittest.main()
