"""Locked task generator and reward rules for follow-up experiments."""
from itertools import combinations, product
from random import Random
from functools import lru_cache
from world import EOS, read, play, score, prompt

SEEDS = (11, 22, 33, 44, 55)
MODES = ("process", "cut", "goal", "both", "course")
CAP = 28
BATCH = 8
GROUP = 8
ROUNDS = 24
PER_LEVEL = 192

@lru_cache(None)
def pools():
    # A new held-out benchmark. Only one-goal RL prompts come from the original pool.
    rng = Random(561017)
    excluded = {prompt(d) for k in ['sft', 'rl', 'dev', 'test', 'long'] for d in read(k)}
    train = {1: read('rl')}
    train[1] = [r for r in train[1] if len(r['g']) == 1]
    test = {}
    for n in (2,3,4):
        rows = []
        for s in product(range(4), repeat=4):
            for ids in combinations(range(4),n):
                for targets in product(*[[x for x in range(4) if x!=s[i]] for i in ids]):
                    r = {'s':list(s), 'g':[list(z) for z in zip(ids,targets)]}
                    if prompt(r) not in excluded:
                        rows.append(r)
        rng.shuffle(rows)
        test[n] = rows[:PER_LEVEL]
        if n < 4:
            train[n] = rows[PER_LEVEL:PER_LEVEL+960]
    return train,test

def schedule(seed, mode):
    train,_ = pools()
    rand = Random(seed)
    groups = {}
    for n in (1,2,3):
        chosen = rand.sample(train[n], BATCH * (ROUNDS//3))
        groups[n] = [chosen[i:i+BATCH] for i in range(0,len(chosen),BATCH)]
    order = [1,2,3]*(ROUNDS//3)
    if mode=='course':
        order.sort()
    else:
        rand.shuffle(order)
    return [groups[n].pop(0) for n in order]

def assess(row,a,mode):
    # The first illegal token caused the failure and remains trainable.
    d = play(row,a)
    if mode in ('process','cut'):
        reward = score(d,'process')
    else:
        # Net fraction of requested objects correctly placed at halt.
        # Initial progress is zero. Opening and closing a lid alone earns nothing.
        reward = d['ok'] + .5*d['progress']
    end = d['steps'] if d['steps']>d['valid'] else len(a)
    keep = end if mode in ('cut','both','course') else len(a)
    return d, reward, end, keep

def combine(row,parts):
    """Concatenate decoded single-object plans only after validating each transition."""
    if len(parts)!=len(row['g']) or any(not a or len(a)>CAP//4 or a[-1]!=EOS or EOS in a[:-1] for a in parts):
        return False
    pos = list(row['s'])
    merged = []
    for sub, a in zip(row['g'],parts):
        task = dict(s=pos, g=[sub])
        if not play(task,a)['ok']:
            return False
        merged.extend(a[:-1])
        pos[sub[0]]=sub[1]
    return len(merged)+1<=CAP and bool(play(row,merged+[EOS])['ok'])
