"""Test the independent checker's rank boundary without research data."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rank_utils import rank_is_hit


class RankTests(unittest.TestCase):
    def test_one_based_hits(self):
        self.assertTrue(rank_is_hit(1, 10))
        self.assertTrue(rank_is_hit(10, 10))
        self.assertFalse(rank_is_hit(11, 10))

    def test_invalid_or_missing_ranks(self):
        for value in (None, "1", 0, -1, True, False, 1.0):
            with self.subTest(value=value):
                self.assertFalse(rank_is_hit(value, 10))


if __name__ == "__main__":
    unittest.main()
