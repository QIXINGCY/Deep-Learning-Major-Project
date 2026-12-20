"""Inspect one held-out plan or replay every test with a given checkpoint."""
import argparse
from policy import *
ap=argparse.ArgumentParser()
ap.add_argument('--adapter',default='runs/guard_11/adapter.pt')
ap.add_argument('--split',choices=['test','long','dev'],default='test')
ap.add_argument('--index',type=int,default=0)
ap.add_argument('--all',action='store_true')
args=ap.parse_args()
m=Policy(42)
if args.adapter!='base':m.load(args.adapter)
if args.all:
    evaluate(m,args.split)
else:
    row=read(args.split)[args.index]
    print(prompt(row))
    a=trim(m.roll(m.inputs([row]),22).tolist()[0])
    print('Generated:',*[VOCAB[i] for i in a])
    print('Reference:',*[VOCAB[i] for i in expert(row)])
    print(play(row,a))
