import unittest
from unittest.mock import patch
from types import SimpleNamespace
from project_storage_budget import check_room,LIMIT,project_bytes

class Budget(unittest.TestCase):
    def test_reserve_is_counted_before_start(self):
        check_room(LIMIT-2_000_000_000,2_000_000_000)
        with self.assertRaises(RuntimeError):check_room(LIMIT-2_000_000_000,2_000_000_001)
    def test_existing_over_budget_blocks_even_zero_reserve(self):
        with self.assertRaises(RuntimeError):check_room(LIMIT+1)
    def test_atomic_file_disappearance_does_not_kill_size_observer(self):
        result=SimpleNamespace(returncode=1,stdout='71246155776 /project\n',
            stderr="du: cannot access '/project/report.tmp': No such file or directory\n")
        with patch('project_storage_budget.subprocess.run',return_value=result):
            self.assertEqual(project_bytes('/project'),71246155776)
    def test_permission_errors_are_not_silently_ignored(self):
        with patch('project_storage_budget.subprocess.run',return_value=SimpleNamespace(
                returncode=1,stdout='12 /project\n',stderr='Permission denied')):
            with self.assertRaises(RuntimeError):project_bytes('/project')

if __name__=='__main__':unittest.main()
