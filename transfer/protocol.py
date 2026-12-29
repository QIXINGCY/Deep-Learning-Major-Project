"""Data only. Never use model output to select tasks, checkpoints, seeds or ordering."""
from functools import lru_cache
from itertools import product, permutations
from random import Random
from pathlib import Path
from extension.protocol import pools, SEEDS, schedule, GROUP, BATCH, CAP
from world import prompt, play

ROOT = Path(__file__).resolve().parent
RUNS = ROOT/'runs'
RES = ROOT/'results'
ROUNDS = 12
COUNT = 192
ARMS = ('start','binary','progress','shuffle_rl','ce','shuffle_ce')
VIEWS = ('three','four','reverse','random')
PERMS = [p for p in permutations(range(4)) if p not in ((0,1,2,3),(3,2,1,0))]
SPLIT_SEED = 781921

def key(row):
    return tuple(row['s']),tuple(sorted(map(tuple,row['g'])))

def reorder(r, permutation):
    return dict(s=r['s'],g=[r['g'][j] for j in permutation])

@lru_cache(None)
def dataset():
    train,test = pools()
    prior={key(r) for seed in SEEDS for b in schedule(seed,'process') for r in b}
    candidate=[r for r in train[3] if key(r) not in prior]
    assert len(candidate)==674
    # Training pool, fresh three-goal evaluation and four-goal evaluation are disjoint.
    rng=Random(SPLIT_SEED)
    rng.shuffle(candidate)
    available=candidate[COUNT:]
    three=candidate[:COUNT]
    old4={key(r) for r in test[4]}
    choices=[]
    for s in product(range(4),repeat=4):
        for t in product(*[[k for k in range(4) if k!=j] for j in s]):
            r=dict(s=list(s),g=[list(z) for z in enumerate(t)])
            if key(r) not in old4:
                choices.append(r)
    assert len(choices)==20736-len(old4)
    four=rng.sample(choices,COUNT)
    reverse=[reorder(r,(3,2,1,0)) for r in four]
    random=[reorder(r,rng.choice(PERMS)) for r in four]
    return available,dict(three=three,four=four,reverse=reverse,random=random)

def batches(seed,mode):
    rng=Random(271000+seed)
    rows=rng.sample(dataset()[0],ROUNDS*BATCH)
    if mode in ('shuffle_rl','shuffle_ce'):
        rows=[reorder(r,rng.sample(range(3),3)) for r in rows]
    return [rows[j:j+BATCH] for j in range(0,len(rows),BATCH)]

def grade(row,actions,mode):
    d=play(row,actions)
    if mode=='binary':return float(d['ok'])
    if mode in ('progress','shuffle_rl'):return d['ok']+.5*d['progress']
    raise ValueError(mode)

def init_path(seed):
    return ROOT.parent/'extension'/'runs'/f'supervised_{seed}'/'adapter.pt'

