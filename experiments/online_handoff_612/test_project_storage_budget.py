import unittest
from project_storage_budget import check_room,LIMIT

class Budget(unittest.TestCase):
    def test_reserve_is_counted_before_start(self):
        check_room(LIMIT-2_000_000_000,2_000_000_000)
        with self.assertRaises(RuntimeError):check_room(LIMIT-2_000_000_000,2_000_000_001)
    def test_existing_over_budget_blocks_even_zero_reserve(self):
        with self.assertRaises(RuntimeError):check_room(LIMIT+1)

if __name__=='__main__':unittest.main()
