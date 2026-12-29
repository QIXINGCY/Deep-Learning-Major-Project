"""Recompute every follow-up metric from raw records without torch or network access."""
import csv
import math
import json
import random
from statistics import mean, stdev
from collections import Counter
from pathlib import Path
from world import expert, play, read, prompt, EOS
from extension.protocol import (SEEDS, MODES, CAP, BATCH, GROUP, ROUNDS, PER_LEVEL,
                                assess, pools, schedule, combine)

ROOT = Path(__file__).parent
RUNS = ROOT/'runs'
DEST = ROOT/'results'
ALL = (*MODES,'supervised')
SEGMENT = ('process','both','course','supervised')
SINGLE = ('sft24','sft48')


def lines(path):
    with open(path,encoding='utf-8') as f:
        return [json.loads(s) for s in f]


def dump(filename, data):
    with open(DEST/filename,'w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=data[0].keys())
        wr.writeheader()
        wr.writerows(data)


def keys():
    return [(m,seed) for m in ALL for seed in SEEDS] + [(m,0) for m in SINGLE]


def path_for(m,seed):
    return RUNS/(f'{m}_{seed}' if seed else m)


def verify_train(folder,mode,seed):
    data=lines(folder/'train.jsonl')
    assert len(data)==ROUNDS
    counters=Counter()
    expected=schedule(seed,'process' if mode=='supervised' else mode)
    for j,(e,batch) in enumerate(zip(data,expected),1):
        assert e['step']==j and e['rows']==batch
        assert all(math.isfinite(v) for v in e.values() if isinstance(v,(float,int)))
        if mode=='supervised':
            continue
        assert len(e['actions'])==BATCH*GROUP==len(e['rewards'])==len(e['keep'])
        assert e['n']==len(batch[0]['g'])
        wins=0
        for i,a in enumerate(e['actions']):
            assert len(a)<=CAP and EOS not in a[:-1]
            assert all(0<=x<=EOS for x in a)
            d,r,end,k=assess(batch[i//GROUP],a,mode)
            assert abs(r-e['rewards'][i])<1e-9 and k==e['keep'][i]
            counters['samples']+=1
            counters['tokens']+=len(a)
            counters['unexecuted']+=len(a)-end
            counters['skipped']+=len(a)-k
            counters['fail']+=1-d['ok']
            counters['suffix']+=len(a)>end
            counters['three_n']+=d['n']==3
            counters['three_ok']+=d['n']==3 and d['ok']
            wins+=d['ok']
        zero=mean(len(set(e['rewards'][i:i+GROUP]))==1 for i in range(0,BATCH*GROUP,GROUP))
        assert zero==e['zero'] and e['success']==wins/(BATCH*GROUP)
    assert data[-1]['secs']>0
    return dict(method=mode,seed=seed,train_sec=data[-1]['secs'],peak_gib=max(r['gib'] for r in data),
                grad_max=max(r['grad'] for r in data),
                zero_pct=100*mean(r.get('zero',0) for r in data) if mode in MODES else '',
                kl=mean(r.get('kl',0) for r in data) if mode in MODES else '',
                **{k:counters[k] for k in ['samples','tokens','unexecuted','skipped','fail','suffix','three_n','three_ok']})


def validate_eval(folder):
    data=lines(folder/'eval.jsonl')
    expected=[r for group in pools()[1].values() for r in group]
    assert len(data)==len(expected)
    for d,r in zip(data,expected):
        assert d['s']==r['s'] and d['g']==r['g']
        a=d['a']
        assert 0<len(a)<=CAP and EOS not in a[:-1] and all(0<=x<=EOS for x in a)
        assert all(d[k]==v for k,v in play(r,a).items())
    return data


def lower(row):
    boxes={b for i,t in row['g'] for b in (row['s'][i],t)}
    return len(boxes)*2+len(row['g'])*2


def distribution(data):
    length=lambda r:len(r['a'])-int(r['a'][-1]==EOS)
    return dict(total=len(data),wins=sum(d['ok'] for d in data),
                success=100*mean(d['ok'] for d in data),
                progress=100*mean(d['progress'] for d in data),
                legality=100*sum(d['valid'] for d in data)/max(1,sum(d['steps'] for d in data)),
                length=mean(length(r) for r in data),
                below_min=100*mean(length(d)<lower(d) for d in data),
                end12=100*mean(length(d)==12 and d['a'][-1]==EOS for d in data),
                template_wins=sum(d['ok'] and d['a']==expert(d) for d in data))


def warm_rows(steps):
    # Same Python RNG, pool, length grouping and chunk order as policy.sft().
    rng=random.Random(42)
    rows=read('sft')
    rng.shuffle(rows)
    batches=[]
    for n in (1,2):
        data=[r for r in rows if len(r['g'])==n]
        batches.extend(data[i:i+32] for i in range(0,len(data),32))
    rng.shuffle(batches)
    return [d for b in batches[:steps] for d in b]


def verify_parts(path,method,seed):
    logs=lines(path/'segments.jsonl')
    assert len(logs)==PER_LEVEL
    train=warm_rows(48 if method=='sft48' else 24)
    if seed:
        name=method if method!='supervised' else 'process'
        train.extend(r for b in schedule(seed,name) for r in b)
    known={prompt(r) for r in train}
    known_plans={tuple(expert(r)) for r in train}
    calls=overlap=actions=seen_plan=0
    for log,row in zip(logs,pools()[1][4]):
        assert row['s']==log['s'] and row['g']==log['g']
        parts=log['parts']
        assert 1<=len(parts)<=4 and combine(row,parts)==log['ok']
        pos=row['s'].copy()
        ok=True
        for j,a in enumerate(parts):
            assert ok and 1<=len(a)<=7 and EOS not in a[:-1]
            assert all(0<=w<=EOS for w in a)
            i,t=row['g'][j]
            sub=dict(s=pos,g=[[i,t]])
            overlap+=prompt(sub) in known
            seen_plan+=tuple(expert(sub)) in known_plans
            calls+=1
            actions+=len(a)
            ok=bool(play(sub,a)['ok'])
            if ok:pos[i]=t
        assert (ok and len(parts)==4)==log['ok']
    time=json.loads((path/'segment_time.json').read_text())
    assert time['attempts']==calls
    return logs,dict(method=method,seed=seed,wins=sum(r['ok'] for r in logs),
                     success=100*mean(r['ok'] for r in logs),calls=calls,
                     generated=actions,seen_prompt=overlap,seen_template=seen_plan,seconds=time['seconds'])


def paired(a,b,seed,n,x,y):
    assert len(x)==len(y)==PER_LEVEL
    assert all(i['s']==j['s'] and i['g']==j['g'] for i,j in zip(x,y))
    delta=[i['ok']-j['ok'] for i,j in zip(x,y)]
    return dict(candidate=a,control=b,seed=seed,level=n,
                better=delta.count(1),worse=delta.count(-1),ties=delta.count(0),pp=100*mean(delta))


def audit():
    DEST.mkdir(exist_ok=True)
    data={}; training=[]; raw=[]; pairs=[]; errors=[]; seg=[]
    for m,seed in keys():
        folder=path_for(m,seed)
        assert (folder/'done').exists(),folder
        if seed:training.append(verify_train(folder,m,seed))
        saved=validate_eval(folder)
        for n in (2,3,4):
            group=[r for r in saved if r['n']==n]
            assert len(group)==PER_LEVEL
            data[m,seed,n]=group
            raw.append(dict(method=m,seed=seed,level=n,**distribution(group)))
            for k,v in Counter(r['err'] for r in group).items():
                errors.append(dict(method=m,seed=seed,level=n,code=k,count=v))
        if m in SEGMENT+SINGLE:
            logs,stats=verify_parts(folder,m,seed)
            pairs.append(paired(m+'_split',m,seed,4,logs,data[m,seed,4]))
            seg.append(stats)
    for a,b in [('cut','process'),('goal','process'),('both','goal'),('both','cut'),
                ('both','process'),('course','both'),('supervised','process')]:
        for seed in SEEDS:
            for n in (2,3,4):
                pairs.append(paired(a,b,seed,n,data[a,seed,n],data[b,seed,n]))
    summary=[]
    for m in (*SINGLE,*ALL):
        for n in (2,3,4):
            subset=[r for r in raw if r['method']==m and r['level']==n]
            values=[r['success'] for r in subset]
            summary.append(dict(method=m,level=n,runs=len(values),mean=mean(values),
                                sd=stdev(values) if len(values)>1 else '',
                                wins=sum(x['wins'] for x in subset),
                                total=sum(x['total'] for x in subset),
                                progress=mean(x['progress'] for x in subset)))
    for fn,rows in [('summary',summary),('per_seed',raw),('training',training),('errors',errors),
                    ('paired',pairs),('segments',seg)]:
        dump(fn+'.csv',rows)
    print('Verified:',sum(d['total'] for d in raw),'one-shot,',sum(d['samples'] for d in training),
          'on-policy,',len(seg)*PER_LEVEL,'segmented attempts')
    for m in (*SINGLE,*ALL):
        print(m,[round(d['mean'],2) for d in summary if d['method']==m],
              [round(d['success'],2) for d in seg if d['method']==m])

if __name__=='__main__':
    audit()
