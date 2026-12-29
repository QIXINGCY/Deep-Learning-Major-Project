import unittest
from unittest.mock import patch

import world
from extension.audit import warm_rows
from extension.protocol import CAP, pools
from transfer.baseline import build_exact, build_table, evaluate_exact, predict, predict_exact


class LookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.moves = build_table()
        cls.exact = build_exact()

    def test_observed_coverage(self):
        seen = {(i, row["s"][i], goal) for row in warm_rows(24)
                if len(row["g"]) == 1 for i, goal in row["g"]}
        self.assertEqual(set(self.moves), seen)
        self.assertEqual(len(seen), 48)
        self.assertEqual(len(self.exact), 24 * 32)

    def test_lookup_without_oracle(self):
        held = pools()[1]
        with patch.object(world, "expert", side_effect=AssertionError("Oracle at test time")):
            for rows in held.values():
                self.assertEqual(evaluate_exact(self.exact, rows),
                                 dict(total=len(rows), hits=0, misses=len(rows), wins=0))
                for row in rows:
                    actions = predict(self.moves, row)
                    self.assertLessEqual(len(actions), CAP)
                    self.assertEqual(actions.count(world.EOS), 1)
                    self.assertTrue(world.play(row, actions)["ok"])

    def test_reordered_goals_and_missing_move(self):
        row = {"s": [0, 1, 2, 3], "g": [[1, 0], [0, 1]]}
        plan = predict(self.moves, row)
        self.assertEqual(plan[:6], list(self.moves[1, 1, 0]))
        self.assertTrue(world.play(row, plan)["ok"])
        incomplete = self.moves.copy()
        del incomplete[0, 0, 1]
        self.assertEqual(predict(incomplete, row), [])

    def test_exact_hit_is_not_automatic_success(self):
        known = warm_rows(24)[0]
        new = pools()[1][4][0]
        self.assertIsNone(predict_exact(self.exact, new))
        self.assertEqual(evaluate_exact(self.exact, [known, new]),
                         dict(total=2, hits=1, misses=1, wins=1))
        wrong = {world.prompt(known): (world.EOS,)}
        self.assertEqual(evaluate_exact(wrong, [known]),
                         dict(total=1, hits=1, misses=0, wins=0))


if __name__ == "__main__":
    unittest.main()
