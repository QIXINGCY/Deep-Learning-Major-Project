import unittest
from collections import Counter
from world import *

class Checks(unittest.TestCase):
    r=dict(s=[0,1,2,3],g=[[0,1]])
    def test_examples(self):
        p=expert(self.r)
        self.assertEqual(p,[0,8,4,1,13,5,16])
        self.assertEqual(play(self.r,p)['ok'],1)
        self.assertEqual(play(self.r,[1,0,8,13,4,5,16])['ok'],1)
        cases={'holding':[0,8,16],'already_open':[0,0],'already_closed':[5],
           'empty':[0,12],'pick_closed':[8],'wrong_goal':[16],'hands_full':[0,8,9],
           'put_closed':[0,8,13],'lid_open':p[:-2]+[16],'timeout':p[:-1],
           'bad_action':[19]}
        for err,a in cases.items(): self.assertEqual(play(self.r,a)['err'],err)
    def test_loops(self):
        a=expert(self.r)
        b=[0,4]*3+a
        gold,loop=[play(self.r,x) for x in (a,b)]
        self.assertEqual(loop['ok'],1)
        self.assertEqual(loop['cycles'],6)
        self.assertGreater(score(loop,'process'),score(gold,'process'))
        self.assertLess(score(loop,'guard'),score(gold,'guard'))
        self.assertEqual(score(loop,'sparse'),score(gold,'sparse'))
        self.assertEqual(play(self.r,a+[1,2,3]),gold)
    def test_untouched(self):
        # Correct target, but cup has moved.
        self.assertEqual(play(self.r,expert(self.r)[:-1]+[1,9,5,3,15,7,16])['ok'],0)
    def test_all(self):
        seen=set()
        for split,count in [('sft',3072),('rl',1920),('dev',192),('test',768),('long',384)]:
            rows=read(split)
            self.assertEqual(len(rows),count)
            for row in rows:
                self.assertNotIn(prompt(row),seen)
                seen.add(prompt(row))
                self.assertEqual(play(row,expert(row))['ok'],1)
                self.assertTrue(all(row['s'][i]!=t for i,t in row['g']))
        self.assertEqual(len(seen),6336)

if __name__=='__main__': unittest.main()
