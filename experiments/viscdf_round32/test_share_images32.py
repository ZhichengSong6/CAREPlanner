import tempfile
import unittest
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


if __name__=='__main__':unittest.main()
