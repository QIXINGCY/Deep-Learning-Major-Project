"""Rebuild transfer statistics from actions. Only the Python standard library is needed."""
from __future__ import annotations
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import csv
import hashlib
import json
from math import isfinite
from random import Random
from statistics import mean, stdev
from world import play, expert, EOS, read, prompt
from extension.protocol import pools, schedule
from transfer.protocol import (ROOT, RUNS, RES, VIEWS, ARMS, CAP, SEEDS, ROUNDS, BATCH,
                               GROUP, COUNT, SPLIT_SEED, batches, dataset, grade, init_path, key)
from transfer.baseline import build_table, build_exact, predict, evaluate_exact

def save(name,rows):
    RES.mkdir(exist_ok=True)
    with (RES/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)

def load(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]

def check(condition,context):
    if not condition: raise ValueError(context)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_design():
    cfg=json.loads((RUNS/'config.json').read_text())
    for filename,k in [('protocol','protocol'),('train','training')]:
        check(digest(ROOT/(filename+'.py'))==cfg[k],filename+' implementation differs')
    for k,v in dict(seeds=list(SEEDS),arms=list(ARMS),views=list(VIEWS),steps=ROUNDS,batch=BATCH,
                    group=GROUP,cap=CAP,eval_count=COUNT,split_seed=SPLIT_SEED,eval_batch=96,
                    rl_lr=.00002,supervised_lr=.0001,beta=.04,temp=1.35,updates=2,clip=.2).items():
        check(cfg[k]==v,k)
    for s in SEEDS:
        if init_path(s).is_file(): check(digest(init_path(s))==cfg['starts'][str(s)],s)
    available,views=dataset()
    history={key(r) for split in ('sft','rl','dev','test','long') for r in read(split)}
    history.update(key(r) for seed in SEEDS for b in schedule(seed,'process') for r in b)
    history.update(key(r) for rows in pools()[1].values() for r in rows)
    train={key(r) for r in available}
    held={key(r) for rows in views.values() for r in rows}
    texts={prompt(r) for rows in views.values() for r in rows}
    check(len(train)==482 and len(held)==COUNT*2 and len(texts)==COUNT*4,'view count')
    check(not ((held & history) or (train & history) or (train & held)),'task overlap')
    for v in VIEWS[2:]:
        check(all(key(a)==key(b) for a,b in zip(views['four'],views[v])),v)
    for s in SEEDS:
        ref=batches(s,'binary')
        check(len({key(r) for b in ref for r in b})==ROUNDS*BATCH,'repeated train task')
        check(batches(s,'shuffle_ce')==batches(s,'shuffle_rl'),s)
        for m in ARMS[1:]:
            b=batches(s,m)
            check([[key(r) for r in t] for t in ref]==[[key(r) for r in t] for t in b],m)
    return cfg

def legal_tokens(a):
    return (0<len(a)<=CAP and (len(a)==CAP or a[-1]==EOS) and EOS not in a[:-1]
            and all(type(x) is int and 0<=x<=EOS for x in a))

def train_stats(folder,m,s):
    logs=load(folder/'train.jsonl')
    check(len(logs)==ROUNDS,folder)
    rl=m not in ('ce','shuffle_ce')
    wins=sampled=0
    for step,(e,rows) in enumerate(zip(logs,batches(s,m)),1):
        check(e['rows']==rows and e['step']==step,(m,s,step))
        check(all(isfinite(e[k]) for k in (['loss','grad','secs','gib']+(['kl','clipped'] if rl else []))),m)
        if not rl:
            check(all(play(r,expert(r))['ok'] for r in rows),'bad demonstration')
            continue
        check(len(e['actions'])==BATCH*GROUP==len(e['rewards']),step)
        for i,(a,r) in enumerate(zip(e['actions'],e['rewards'])):
            row=rows[i//GROUP]
            check(legal_tokens(a) and abs(grade(row,a,m)-r)<1e-9,(folder,step,i))
            wins+=play(row,a)['ok']
            sampled+=1
        zero=mean(len(set(e['rewards'][i:i+GROUP]))==1 for i in range(0,len(e['actions']),GROUP))
        check(zero==e['zero'],(m,s,step,'zero'))
    return dict(method=m,seed=s,seconds=logs[-1]['secs'],peak_gib=max(e['gib'] for e in logs),
                grad_max=max(e['grad'] for e in logs),kl=mean(e['kl'] for e in logs) if rl else '',
                zero_pct=100*mean(e['zero'] for e in logs) if rl else '',
                sampled=sampled,wins=wins,expert_labels=0 if rl else ROUNDS*BATCH)

def validate(folder):
    rows=load(folder/'eval.jsonl')
    check(len(rows)==len(VIEWS)*COUNT,folder)
    out={}
    for j,(v,expected) in enumerate(dataset()[1].items()):
        records=rows[j*COUNT:(j+1)*COUNT]
        for i,(r,d) in enumerate(zip(expected,records)):
            check(d['s']==r['s'] and d['g']==r['g'] and v==d['view'],(folder,v,i))
            check(legal_tokens(d['a']),(folder,v,i,'invalid token'))
            check(all(d[k]==x for k,x in play(r,d['a']).items()),(folder,v,i,'replay'))
        out[v]=records
    return out

def bootstrap(matrix,reps=4000):
    """Crossed resampling. The same sampled task indices apply to every sampled seed."""
    rng=Random(205321)
    n,k=len(matrix),len(matrix[0])
    boot=[]
    for _ in range(reps):
        ids=rng.choices(range(n),k=n)
        columns=list(map(sum,zip(*(matrix[s] for s in ids))))
        boot.append(100*sum(rng.choices(columns,k=k))/(n*k))
    boot.sort()
    return boot[int(.025*reps)],boot[int(.975*reps)-1]

def contrast(outcomes):
    comparisons=[('progress','binary','four'),('binary','start','four'),('progress','start','four'),
                 ('ce','start','four'),('progress','ce','four'),('start','start','reverse'),
                 ('start','start','random')]
    for a,b in [('shuffle_rl','progress'),('shuffle_ce','ce'),('shuffle_rl','shuffle_ce')]:
        for v in ['four','reverse','random','all3']:comparisons.append((a,b,v))
    paired=[]; summary=[]
    for a,b,v in comparisons:
        u='four' if a==b else v
        matrix=[]; deltas=[]
        for s in SEEDS:
            d=[x-y for x,y in zip(outcomes[a,s,v],outcomes[b,s,u])]
            check(len(d)==COUNT,(a,b,s))
            matrix.append(d)
            deltas.append(100*mean(d))
            paired.append(dict(candidate=a,view=v,control=b,control_view=u,seed=s,
                               better=d.count(1),worse=d.count(-1),ties=d.count(0),pp=deltas[-1]))
        lo,hi=bootstrap(matrix)
        loo=[mean(deltas[:i]+deltas[i+1:]) for i in range(len(SEEDS))]
        summary.append(dict(candidate=a,view=v,control=b,control_view=u,pp=mean(deltas),sd=stdev(deltas),
                            positive=sum(x>0 for x in deltas),negative=sum(x<0 for x in deltas),
                            low95=lo,high95=hi,loo_min=min(loo),loo_max=max(loo)))
    save('paired',paired)
    save('contrasts',summary)

def reference_scores():
    table=build_table()
    exact=build_exact()
    check(len(table)==48 and len(exact)==768,'training demonstration coverage')
    rows=[]
    for view,items in dataset()[1].items():
        exact_result=evaluate_exact(exact,items)
        templates=sum(play(r,predict(table,r))['ok'] for r in items)
        rows.append(dict(view=view,table_keys=len(table),template_wins=templates,**exact_result))
    save('controls',rows)

def canonical_counterfactual(records,mode,seed):
    """Deterministic preprocessing, reusing exact predictions for identical prompts."""
    results=[]
    for view in ('reverse','random'):
        corrected=broken=success=same=0
        for permuted,original in zip(records[view],records['four']):
            normalized=dict(s=permuted['s'],g=sorted(permuted['g']))
            check(prompt(normalized)==prompt(original),'canonical prompt mismatch')
            ok=play(permuted,original['a'])['ok']
            check(ok==original['ok'],'changed task semantics')
            success+=ok
            corrected+=int(ok and not permuted['ok'])
            broken+=int(permuted['ok'] and not ok)
            same+=int(original['a']==permuted['a'])
        results.append(dict(method=mode,seed=seed,view=view,total=COUNT,canonical_wins=success,
                            rescued=corrected,lost=broken,same_plan=same))
    return results

def main():
    cfg=verify_design()
    reference_scores()
    outcomes={}; details=[]; stats=[]; errors=[]; canonicalized=[]
    for s in SEEDS:
        for m in ARMS:
            folder=RUNS/f'{m}_{s}'
            done=json.loads((folder/'done').read_text())
            check(done['seed']==s and done['arm']==m,folder)
            if m=='start':
                check(done['sha256']==cfg['starts'][str(s)],folder)
            else:
                stats.append(train_stats(folder,m,s))
                ckpt=folder/'adapter.pt'
                if ckpt.is_file(): check(digest(ckpt)==done['sha256'],ckpt)
            records=validate(folder)
            canonicalized.extend(canonical_counterfactual(records,m,s))
            for v,group in records.items():
                flags=[d['ok'] for d in group]
                outcomes[m,s,v]=flags
                canonical=records['three' if v=='three' else 'four']
                details.append(dict(method=m,seed=s,view=v,wins=sum(flags),total=COUNT,
                    pct=100*mean(flags),progress=100*mean(d['progress'] for d in group),
                    input_template=sum(d['ok'] and d['a']==expert(d) for d in group),
                    sorted_template=sum(d['ok'] and d['a']==expert(c) for d,c in zip(group,canonical)),
                    same_actions=sum(d['a']==c['a'] for d,c in zip(group,canonical))))
                for error,n in sorted(Counter(d['err'] for d in group).items()):
                    errors.append(dict(method=m,seed=s,view=v,error=error,count=n))
            outcomes[m,s,'all3']=[int(all(bits)) for bits in zip(*(outcomes[m,s,v] for v in VIEWS[1:]))]
    summary=[]
    for m in ARMS:
        for v in (*VIEWS,'all3'):
            sub=[outcomes[m,s,v] for s in SEEDS]
            pct=[100*mean(row) for row in sub]
            summary.append(dict(method=m,view=v,wins=sum(map(sum,sub)),total=COUNT*len(SEEDS),
                                mean=100*sum(map(sum,sub))/(COUNT*len(SEEDS)),sd=stdev(pct),**{f'seed{s}':x for s,x in zip(SEEDS,pct)}))
        print(m, [str(Decimal(str(d['mean'])).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)) for d in summary if d['method']==m])
    for name,data in [('per_seed',details),('summary',summary),('training',stats),('errors',errors)]:save(name,data)
    contrast(outcomes)
    save('canonicalized',canonicalized)
    print('Verified',sum(len(outcomes[m,s,v]) for m in ARMS for s in SEEDS for v in VIEWS),'outputs,',
          sum(r['sampled'] for r in stats),'rollouts,',sum(r['expert_labels'] for r in stats),'supervised tasks')

if __name__=='__main__':main()
