"""Exploratory stratification: do guarded rewards also affect valid plans?"""
from analyze import *
def shortest(r):
    boxes={v for i,t in r['g'] for v in [r['s'][i],t]}
    # A tight bound: open all affected lids, do one pick and drop per goal, then close.
    plan=sorted(boxes)+[a for i,t in r['g'] for a in [8+i,12+t]]+[4+b for b in sorted(boxes)]+[EOS]
    assert play(r,plan)['ok']
    return plan
def diagnostic():
    records=[]; bykind=[]; rates=[]
    for split in ['sft','test','long']:
        rows=read(split)
        for n in sorted(set(len(r['g']) for r in rows)):
            group=[r for r in rows if len(r['g'])==n]
            g=[play(r,expert(r)) for r in group]
            records.append(dict(split=split,n=n,total=len(g),expert_revisits=sum(d['cycles']>0 for d in g),
              expert_repeats=sum(d['repeat']>0 for d in g),
              minimum_length=mean(len(shortest(r))-1 for r in group),demo_length=6*n))
    for name in BASE+[m+'_'+str(s) for m in MODES for s in SEEDS]:
        method,_,seed=name.partition('_')
        for split in ['test','long']:
            data=lines(ROOT/f'{name}_{split}.jsonl' if not seed else ROOT/name/(split+'.jsonl'))
            for n in sorted(set(d['n'] for d in data)):
                alln=[d for d in data if d['n']==n]
                wins=[d for d in alln if d['ok']]
                rates.append(dict(method=method,seed=seed,n=n,wins=len(wins),
                    target_end=100*mean(d['a'][-1]==EOS and len(d['a'])==6*n+1 for d in alln),
                    early12=100*mean(d['a'][-1]==EOS and len(d['a'])==13 for d in alln),
                    short_legal=100*mean((len(d['a'])-int(d['a'][-1]==EOS))<len(shortest(d))-1 for d in alln),
                    repeats=sum(d['cycles']>0 for d in wins),
                    extra=mean(len(d['a'])-len(shortest(d)) for d in wins) if wins else ''))
                if n==2:
                    for b in [0,1]:
                        sample=[d for d in alln if int(play(d,expert(d))['cycles']>0)==b]
                        bykind.append(dict(method=method,seed=seed,expert_cycle=b,**stats(sample)))
    write('plan_lengths',rates)
    write('demo_audit',records)
    write('stratified',bykind)
if __name__=='__main__':diagnostic()
