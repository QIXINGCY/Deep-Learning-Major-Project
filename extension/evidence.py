"""Original template audit plus follow-up diagnostics, all from frozen logs."""
from extension.audit import *
from itertools import chain
from world import score

def original():
    train=warm_rows(24)
    exact=total=0
    comparison=[]
    for m in ('sparse','process','guard'):
        for seed in (11,22,33):
            path=Path('runs')/f'{m}_{seed}'
            online=lines(path/'rollouts.jsonl')
            shown=train+[r for group in online for r in group['rows']]
            labels={tuple(expert(r)) for r in shown}
            outcomes=lines(path/'test.jsonl')+lines(path/'long.jsonl')
            for r in outcomes:
                assert r['ok']==play(r,r['a'])['ok']
            exact+=sum(d['a']==expert(d) and d['ok'] for d in outcomes)
            total+=sum(d['ok'] for d in outcomes)
            for seen in (True,False):
                data=[d for d in outcomes if d['n']==2 and (tuple(expert(d)) in labels)==seen]
                comparison.append(dict(method=m,seed=seed,seen=seen,total=len(data),
                                       wins=sum(d['ok'] for d in data)))
    dump('original_templates.csv',comparison)
    return dict(exact=exact,total=total)

def training_analysis():
    bylevel=[]
    for m in MODES:
        for seed in SEEDS:
            traces=lines(path_for(m,seed)/'train.jsonl')
            for n in (1,2,3):
                subset=[v for v in traces if v['n']==n]
                assert len(subset)==8
                c=Counter()
                for v in subset:
                    for j,a in enumerate(v['actions']):
                        d,_,end,keep=assess(v['rows'][j//GROUP],a,m)
                        c['valid_tokens']+=d['valid']
                        c['count']+=1
                        c['solved']+=d['ok']
                        c['usable']+=keep
                        c['unexecuted']+=len(a)-end
                        c['emitted']+=len(a)
                        c['cycle']+=int(bool(d['cycles']))
                bylevel.append(dict(method=m,seed=seed,level=n,zero=mean(t['zero'] for t in subset),
                                    **c))
    dump('train_levels.csv',bylevel)

def comparisons():
    paired=read_csv('paired')
    contrasts=[]
    for a,b in sorted({(r['candidate'],r['control']) for r in paired}):
        for n in (2,3,4):
            sub=[r for r in paired if r['candidate']==a and r['control']==b and int(r['level'])==n]
            if len(sub)<2:continue
            v=[float(r['pp']) for r in sub]
            contrasts.append(dict(candidate=a,control=b,level=n,delta=mean(v),sd=stdev(v),
                   low=min(v),high=max(v),positive=sum(x>0 for x in v),
                   negative=sum(x<0 for x in v),ties=sum(x==0 for x in v)))
    dump('contrasts.csv',contrasts)
    # Controlled 2 x 2 comparisons; positive sign means higher completion.
    rows=read_csv('per_seed')
    effects=[]
    for n in (2,3,4):
        for seed in SEEDS:
            x={r['method']:float(r['success']) for r in rows if int(r['level'])==n and int(r['seed'])==seed}
            p,c,g,b=[x[k] for k in MODES[:4]]
            effects.append(dict(seed=seed,level=n,cut=((c-p)+(b-g))/2,
                                goal=((g-p)+(b-c))/2,interaction=(b-g)-(c-p)))
    dump('factorial.csv',effects)

def read_csv(filename):
    with open(DEST/(filename+'.csv'),encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def transitions():
    """Quantify warm-template coverage for all potential single-goal calls."""
    rows=pools()[1][4]
    coverage=[]
    for m,seed in keys():
        if m not in SEGMENT+SINGLE: continue
        train=warm_rows(48 if m=='sft48' else 24)
        if seed:
            train+=list(chain.from_iterable(schedule(seed, 'process' if m=='supervised' else m)))
        observed={prompt(d) for d in train}
        logs=lines(path_for(m,seed)/'segments.jsonl')
        counts=Counter()
        for row,log in zip(rows,logs):
            state=row['s'].copy()
            overlaps=0
            for i,t in row['g']:
                overlaps+=int(prompt(dict(s=state,g=[[i,t]])) in observed)
                state[i]=t
            counts['seen' if overlaps else 'unseen']+=1
            counts['seen_ok' if overlaps else 'unseen_ok']+=log['ok']
        coverage.append(dict(method=m,seed=seed,**{k:counts[k] for k in ('seen','unseen','seen_ok','unseen_ok')}))
    dump('subtask_overlap.csv',coverage)

def extra_checks():
    fixed=[]
    stability=[]
    for m,seed in keys():
        folder=path_for(m,seed)
        if m in MODES:
            rows=lines(folder/'train.jsonl')
            for e in rows:
                assert all(math.isfinite(e[k]) for k in ('loss','kl','grad','clipped'))
                stability.append(dict(method=m,seed=seed,**{k:e[k] for k in
                           ['step','n','grad','kl','clipped','loss','success','zero']}))
        if m not in SEGMENT+SINGLE:
            continue
        frozen=lines(folder/'static.jsonl')
        dynamic=lines(folder/'segments.jsonl')
        t=json.loads((folder/'static_time.json').read_text())
        assert t['attempts']==4*PER_LEVEL and t['seconds']>0
        diff=0
        for a,b in zip(frozen,dynamic):
            p=a['parts']
            assert len(p)==4
            assert all(1<=len(x)<=CAP//4 and EOS not in x[:-1] and all(0<=u<=EOS for u in x) for x in p)
            assert a['ok']==int(combine(a,p))
            diff+=int(p[0]!=b['parts'][0])
        comparison=paired('updated','static',seed,4,dynamic,frozen)
        fixed.append(dict(method=m,seed=seed,static_wins=sum(r['ok'] for r in frozen),
                        updated_wins=sum(r['ok'] for r in dynamic),total=PER_LEVEL,
                        better=comparison['better'],worse=comparison['worse'],ties=comparison['ties'],
                        updated_minus_static_pp=comparison['pp'],first_disagreements=diff,**t))
    dump('static_control.csv',fixed)
    dump('stability.csv',stability)
    print('Checked',len(fixed)*PER_LEVEL,'static plans and',len(stability),'GRPO batches')

def matched_rewards():
    """Re-score identical groups, so outcome variation cannot be due to a new policy."""
    out=[]
    for seed in SEEDS:
        for e in lines(path_for('process',seed)/'train.jsonl'):
            for i,row in enumerate(e['rows']):
                plans=e['actions'][i*GROUP:(i+1)*GROUP]
                outcomes=[play(row,a) for a in plans]
                result={k:int(len({score(d,k) for d in outcomes})>1) for k in ('sparse','process','guard')}
                result['goal']=int(len({assess(row,a,'goal')[1] for a in plans})>1)
                out.append(dict(seed=seed,step=e['step'],index=i,level=e['n'],
                                wins=sum(d['ok'] for d in outcomes),**result))
    assert len(out)==len(SEEDS)*ROUNDS*BATCH
    dump('matched_rewards.csv',out)

if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    print('Original:',original())
    training_analysis()
    comparisons()
    transitions()
    matched_rewards()
    extra_checks()
