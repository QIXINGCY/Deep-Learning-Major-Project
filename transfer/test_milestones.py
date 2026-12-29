import unittest

from transfer.milestones import milestones, summarize
from world import EOS


class MilestoneTests(unittest.TestCase):
    row = {"s": [0, 1, 2, 3], "g": [[0, 1], [1, 0], [2, 3], [3, 2]]}
    apple = [0, 8, 4, 1, 13, 5]
    cup = [1, 9, 5, 0, 12, 4]
    book = [2, 10, 6, 3, 15, 7]
    ball = [3, 11, 7, 2, 14, 6]

    def test_order_free_and_no_implicit_success(self):
        plan = self.ball + self.book + self.cup + self.apple
        self.assertEqual(milestones(self.row, self.ball), ({1}, 0))
        self.assertEqual(milestones(self.row, plan), ({1, 2, 3, 4}, 0))
        self.assertEqual(milestones(self.row, plan + [EOS]), ({1, 2, 3, 4}, 1))

    def test_no_prefix_after_error_or_end(self):
        # A second close of A is illegal. The suffix must never count.
        rest = self.cup + self.book + self.ball + [EOS]
        for stop in (4, EOS):
            self.assertEqual(milestones(self.row, self.apple + [stop] + rest), ({1}, 0))

    def test_open_lids_can_skip_one(self):
        # Open A and B, swap two objects, then close both lids.
        plan = [0, 1, 8, 13, 9, 12, 4, 5]
        self.assertEqual(milestones(self.row, plan[:-1]), (set(), 0))
        self.assertEqual(milestones(self.row, plan), ({2}, 0))

    def test_other_items_must_be_restored(self):
        # Put cup in C instead of A, then complete apple's correct move.
        misplaced = [1, 9, 5, 2, 14, 6]
        self.assertEqual(milestones(self.row, misplaced + self.apple), (set(), 0))
        # Pick up the cup before closing the final lid. Hand is still full.
        holding = self.apple[:-1] + [9, 5]
        self.assertEqual(milestones(self.row, holding), (set(), 0))

    def test_count_revisits_only_once(self):
        plan = self.apple + [1, 8, 5, 0, 12, 4] + self.apple + [EOS]
        result = summarize("process", 11, [dict(self.row, a=plan, ok=0)])
        self.assertEqual(result, dict(method="process", seed=11, total=1,
                                      k1=1, k2=0, k3=0, k4=0, wins=0))


if __name__ == "__main__":
    unittest.main()
