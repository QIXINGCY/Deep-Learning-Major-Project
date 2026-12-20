"""Decode one held-out task and compare recorded plans. CPU, standard library only."""
from analyze import *
import argparse,sys
if not sys.stdout.isatty():sys.stdout.reconfigure(encoding='utf-8')
ap=argparse.ArgumentParser()
ap.add_argument('--level',choices=[1,2,3],type=int,default=2)
ap.add_argument('--index',type=int,default=0,choices=range(384),metavar='0..383')
ap.add_argument('--seed',choices=SEEDS,type=int,default=11)
arg=ap.parse_args()
items=['苹果','杯子','书','球']
actions=['打开'+s for s in BOX]+['关闭'+s for s in BOX]+['拿'+s for s in items]+['放入'+s for s in BOX]+['结束']
def decode(a):
    return ' → '.join(actions[i] for i in a)
for m in BASE+MODES:
    split='long' if arg.level==3 else 'test'
    path=ROOT/(m+'_'+split+'.jsonl') if m in BASE else ROOT/(m+'_'+str(arg.seed))/(split+'.jsonl')
    row=[d for d in lines(path) if d['n']==arg.level][arg.index]
    if m=='base':
        print('初始位置','，'.join(items[j]+'在'+BOX[k] for j,k in enumerate(row['s'])))
        print('目标','，'.join(items[j]+'移到'+BOX[k] for j,k in row['g']))
        print('示范',decode(expert(row)))
    result=play(row,row['a'])
    print('\n',m,'成功' if result['ok'] else '失败 '+result['err'])
    print(decode(row['a'][:result['steps']+int(result['err'] in ['ok','holding','wrong_goal','lid_open'])]))
