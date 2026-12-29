"""Validate split invariants and isolate the information given to each branch."""
import unittest
from world import EOS, expert, play, prompt
from transfer.protocol import *
from transfer.audit import bootstrap, legal_tokens

class TestTransfer(unittest.TestCase):
    def test_identity_and_holdout(self):
        available,test=dataset()
        historical={key(r) for rows in pools()[1].values() for r in rows}
        historical.update(key(r) for s in SEEDS for b in schedule(s,'process') for r in b)
        held={key(r) for rows in test.values() for r in rows}
        self.assertEqual(len(held),COUNT*2)
        self.assertTrue(held.isdisjoint(historical|{key(r) for r in available}))
        for trio in zip(*(test[v] for v in VIEWS[1:])):
            self.assertEqual(len({prompt(r) for r in trio}),3)
            self.assertEqual(len({key(r) for r in trio}),1)
            for r in trio:
                for q in trio:
                    self.assertTrue(play(q,expert(r))['ok'])
                self.assertEqual(grade(r,expert(r),'binary'),1.)
                self.assertEqual(grade(r,expert(r),'progress'),1.5)
                self.assertEqual(grade(r,expert(r)[:6]+[EOS],'progress'),.125)

    def test_matching(self):
        for s in SEEDS:
            ref=batches(s,'ce')
            self.assertEqual(ref,batches(s,'progress'))
            self.assertEqual(ref,batches(s,'binary'))
            perm=batches(s,'shuffle_rl')
            self.assertEqual(perm,batches(s,'shuffle_ce'))
            self.assertNotEqual(ref,perm)
            self.assertEqual([key(r) for b in ref for r in b],[key(r) for b in perm for r in b])

    def test_bounds(self):
        self.assertFalse(legal_tokens([1,EOS,2]))
        self.assertFalse(legal_tokens([0,1]))
        self.assertFalse(legal_tokens([17,EOS]))
        self.assertTrue(legal_tokens([1]*CAP))
        self.assertEqual(bootstrap([[1]*4]*3,128),(100,100))

if __name__=='__main__':
    unittest.main()
