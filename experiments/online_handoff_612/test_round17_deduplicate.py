import tempfile,unittest
from pathlib import Path
from zipfile import ZipFile
from round17_deduplicate import matching_member

class DuplicateSafety(unittest.TestCase):
 def test_exact_bytes_required_and_unique_sources_never_removed(self):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'input.bag';z=Path(d)/'original.zip';p.write_bytes(b'raw original')
        with ZipFile(z,'w') as out:out.writestr('run/input.bag',p.read_bytes())
        self.assertEqual(matching_member(p,z,'run/input.bag')['bytes'],12)
        p.write_bytes(b'raw differnt')
        with self.assertRaises(ValueError):matching_member(p,z,'run/input.bag')
        self.assertEqual(p.read_bytes(),b'raw differnt')

if __name__=='__main__':unittest.main()
