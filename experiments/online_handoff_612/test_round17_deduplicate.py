import tempfile,unittest
from pathlib import Path
from zipfile import ZipFile
from round17_deduplicate import matching_member,matching_streams

class DuplicateSafety(unittest.TestCase):
 def test_exact_bytes_required_and_unique_sources_never_removed(self):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'input.bag';z=Path(d)/'original.zip';p.write_bytes(b'raw original')
        with ZipFile(z,'w') as out:out.writestr('run/input.bag',p.read_bytes())
        self.assertEqual(matching_member(p,z,'run/input.bag')['bytes'],12)
        p.write_bytes(b'raw differnt')
        with self.assertRaises(ValueError):matching_member(p,z,'run/input.bag')
        self.assertEqual(p.read_bytes(),b'raw differnt')

 def test_stream_batch_preserves_every_file_when_one_differs(self):
    with tempfile.TemporaryDirectory() as d:
        base=Path(d);(base/'run').mkdir();a=base/'run/a.csv';b=base/'run/b.json'
        a.write_bytes(b'first');b.write_bytes(b'second');archive=base/'original.zip'
        with ZipFile(archive,'w') as z:
            z.writestr('run/a.csv',b'first');z.writestr('run/b.json',b'second')
        self.assertEqual(len(matching_streams(base,archive)),2)
        b.write_bytes(b'change')
        with self.assertRaises(ValueError):matching_streams(base,archive)
        self.assertEqual(a.read_bytes(),b'first');self.assertEqual(b.read_bytes(),b'change')

if __name__=='__main__':unittest.main()
