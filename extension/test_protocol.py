import unittest
from extension.protocol import (SEEDS, MODES, CAP, PER_LEVEL, ROUNDS, BATCH, EOS,
                               prompt, play, schedule, pools, assess, read, combine)
from world import expert

class ProtocolTest(unittest.TestCase):
    row = dict(s=[0,1,2,3],g=[[0,2],[1,3]])

    def test_cut(self):
        a=[0,8,7,3,13,EOS]
        d,_,end,keep=assess(self.row,a,'cut')
        self.assertEqual((d['err'],end,keep),('already_closed',3,3))
        self.assertEqual(assess(self.row,a,'process')[-1],len(a))
        for valid in [[EOS],[0,4,EOS],[0,8],expert(self.row)]:
            self.assertEqual(assess(self.row,valid,'both')[-1],len(valid))

    def test_reward(self):
        first=expert(self.row)[:6]
        second=expert(self.row)[6:]
        self.assertEqual(assess(self.row,first+[EOS],'goal')[1],.25)
        self.assertEqual(assess(self.row,first+[2,8,EOS],'goal')[1],0)
        self.assertEqual(assess(self.row,[0,4]*3+first+second,'both')[1],1.5)
        self.assertGreater(assess(self.row,[0,4]*3+first+second,'cut')[1],1.5)

    def test_composition(self):
        a=[0,8,4,2,14,6,EOS]
        b=[1,9,5,3,15,7,EOS]
        self.assertTrue(combine(self.row,[a,b]))
        self.assertFalse(combine(self.row,[b,a]))
        self.assertFalse(combine(self.row,[a]))
        self.assertFalse(combine(self.row,[[EOS],b]))
        self.assertFalse(combine(self.row,[a,b,b]))
        self.assertFalse(combine(self.row,[a+[EOS],b]))

    def test_disjoint(self):
        old={prompt(d) for k in ['sft','rl','dev','test','long'] for d in read(k)}
        train,test=pools()
        held=[prompt(r) for rows in test.values() for r in rows]
        self.assertEqual(len(set(held)),3*PER_LEVEL)
        self.assertTrue(set(held).isdisjoint(old))
        self.assertTrue(set(held).isdisjoint({prompt(r) for rows in train.values() for r in rows}))
        for n,rs in test.items():
            for r in rs:
                self.assertEqual(len(r['g']),n)
                self.assertTrue(play(r,expert(r))['ok'])
                self.assertLessEqual(len(expert(r)),CAP)
        for seed in SEEDS:
            base=schedule(seed,'process')
            self.assertEqual(len(base),ROUNDS)
            self.assertEqual(len({prompt(d) for batch in base for d in batch}),ROUNDS*BATCH)
            for mode in MODES:
                want=sorted(base,key=lambda b:len(b[0]['g'])) if mode=='course' else base
                self.assertEqual(want,schedule(seed,mode))

if __name__=="__main__":unittest.main()
