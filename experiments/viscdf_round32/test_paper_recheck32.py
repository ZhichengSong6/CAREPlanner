import tempfile
import unittest
from pathlib import Path
from common32 import save,sha
from paper_recheck32 import IsolatedWriter


class WriterTests(unittest.TestCase):
    def test_new_bytes_and_unchanged_historical_sidecar(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);old=root/'old';new=root/'new';p=old/'PKG/table.json'
            save(p,{'number':7});h=sha(p);writer=IsolatedWriter(old,new)
            writer(p,{'number':7});rows=[dict(name='table',file=str(p),sha256=h)]
            self.assertEqual(len(writer.verify(rows)),1)
            writer(p,{'number':8})
            with self.assertRaises(RuntimeError):writer.verify(rows)
            self.assertEqual(sha(p),h)
    def test_unexpected_writer_and_missing_regeneration_rejected(self):
        with tempfile.TemporaryDirectory()as d:
            r=Path(d);writer=IsolatedWriter(r/'old',r/'new')
            with self.assertRaises(RuntimeError):writer(r/'outside.json',{})
            with self.assertRaises(RuntimeError):writer.verify([dict(name='x',file=str(r/'old/x'),sha256='none')])


if __name__=='__main__':unittest.main()
