"""A text-only, deterministic manipulation simulator. No gold plan is used by the verifier."""
from itertools import product, combinations
from random import Random
from pathlib import Path
import json

ITEMS = ('apple','cup','book','ball')
BOX = 'ABCD'
VOCAB = list('ABCDEFGH') + list(ITEMS) + list('IJKL') + ['END']
EOS = 16
RULE = """Move the requested items. Four bins A B C D start closed. One gripper, independent lids. Leave all bins closed, other items unchanged. Use only these space-separated commands:
A B C D open respective bin; E F G H close respective bin; apple cup book ball pick from open bin; I J K L put held item in respective open bin; END finish."""
def prompt(row):
    names = lambda pairs: ', '.join(ITEMS[i]+' in '+BOX[j] for i,j in pairs)
    return RULE+'\nStart: '+names(enumerate(row['s']))+'.\nGoal: '+names(row['g'])+'.\nPlan:'

def expert(row):
    out=[]
    for i,t in row['g']:
        s=row['s'][i]
        out.extend([s,8+i,4+s,t,12+t,4+t])
    return out+[EOS]

def play(row, actions):
    pos=list(row['s'])
    goal=pos.copy()
    req=dict(row['g'])
    for i,t in req.items(): goal[i]=t
    held=-1
    opened=set()
    seen=set()
    useful=unique=repeat=valid=steps=0
    visited={(tuple(pos),())}
    cycles=0
    err='timeout'
    for a in actions:
        if a==EOS:
            if held>=0: err='holding'
            elif pos!=goal: err='wrong_goal'
            elif opened: err='lid_open'
            else: err='ok'
            break
        steps+=1
        event=None
        b=a%4
        if 0<=a<4:
            if b in opened: err='already_open'; break
            opened.add(b)
            if any(pos[i]!=t and (pos[i]==b or (held==i and t==b)) for i,t in req.items()):
                event=('open',b)
        elif 4<=a<8:
            if b not in opened: err='already_closed'; break
            opened.remove(b)
        elif 8<=a<12:
            if held>=0: err='hands_full'; break
            if pos[b] not in opened: err='pick_closed'; break
            if b in req and pos[b]!=goal[b]: event=('pick',b)
            held=b
            pos[b]=-1
        elif 12<=a<16:
            if held<0: err='empty'; break
            if b not in opened: err='put_closed'; break
            if held in req and b==goal[held]: event=('place',held)
            pos[held]=b
            held=-1
        else:
            err='bad_action';break
        valid+=1
        if event:
            useful+=1
            if event not in seen: unique+=1
            else: repeat+=1
            seen.add(event)
        state=(tuple(pos),tuple(sorted(opened)))
        cycles+=int(state in visited)
        visited.add(state)
    return dict(ok=int(err=='ok'),err=err,valid=valid,steps=steps,cycles=cycles,
                useful=useful,unique=unique,repeat=repeat,n=len(req),
                progress=sum(pos[i]==t for i,t in req.items())/len(req))

def score(d,mode):
    if mode=='sparse': return float(d['ok'])
    if mode=='process': return d['ok']+0.5*d['useful']/(4*d['n'])
    if mode=='guard': return d['ok']+0.5*d['unique']/(4*d['n'])-0.1*d['cycles']
    raise KeyError(mode)

def generate():
    rng=Random(20261214)
    bins={k:[] for k in ('sft','rl','dev','test','long')}
    for size in (1,2,3):
        pool=[]
        for s in product(range(4),repeat=4):
            for take in combinations(range(4),size):
                for ds in product(*[[j for j in range(4) if j!=s[i]] for i in take]):
                    pool.append(dict(s=s,g=tuple(zip(take,ds))))
        rng.shuffle(pool)
        if size==3: bins['long']=pool[:384]; continue
        for key,count in [('sft',1536),('rl',960),('dev',96),('test',384)]:
            bins[key]+=pool[:count]
            del pool[:count]
    Path('data').mkdir(exist_ok=True)
    for key,rows in bins.items():
        rng.shuffle(rows)
        with open('data/'+key+'.jsonl','w') as f:
            for row in rows:
                assert play(row,expert(row))['ok']
                print(json.dumps(row),file=f)

def read(split):
    with open('data/'+split+'.jsonl') as f:return [json.loads(x) for x in f]

if __name__=='__main__':
    generate()
    sample=read('long')[0]
    print(prompt(sample),[VOCAB[i] for i in expert(sample)])
