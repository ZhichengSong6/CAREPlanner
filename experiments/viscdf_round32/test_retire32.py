import tempfile
import unittest
from pathlib import Path
from retire32 import attempted_reads


class ReadsTests(unittest.TestCase):
    def parse(self,text):
        with tempfile.TemporaryDirectory()as d:
            p=Path(d)/'trace';p.write_text(text);return attempted_reads(p)
    def test_older_trace_without_fd_paths_and_dirfd_opens(self):
        a,b=self.parse('100 openat(AT_FDCWD, "/project/old.bin", O_RDONLY) = 3\n101 openat(5, "relative.bin", O_RDONLY) = 4\n')
        self.assertEqual(a,{'/project/old.bin'});self.assertIn('relative.bin',b)
    def test_failed_and_unfinished_retained_conservatively(self):
        a,b=self.parse('100 openat(AT_FDCWD, "/project/old.bin", O_RDONLY <unfinished ...>\n100 <... openat resumed>) = 3\n101 openat(AT_FDCWD, "absent.bin", O_RDONLY) = -1 ENOENT\n')
        self.assertIn('/project/old.bin',a);self.assertIn('absent.bin',b)
    def test_exec_arguments_are_not_file_paths(self):
        a,b=self.parse('100 execve("/usr/bin/python3", ["python3", "-c", "import sys"], 0x0) = 0\n')
        self.assertEqual(a,{'/usr/bin/python3'});self.assertNotIn('import sys',b)
    def test_unresolved_success_prevents_plan(self):
        with self.assertRaises(RuntimeError):self.parse('100 openat(AT_FDCWD, 0x1234, O_RDONLY) = 3\n')


if __name__=='__main__':unittest.main()
