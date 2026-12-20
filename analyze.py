"""Re-score all recorded trajectories on CPU, then summarize across paired training seeds."""
from world import *
from collections import Counter
from statistics import mean,stdev
import csv,math

ROOT=Path('runs')
OUT=Path('results')
MODES=['sparse','process','guard']
SEEDS=[11,22,33]
BASE=['base','sft','continued']
def lines(path):
    with open(path) as f:return [json.loads(s) for s in f]
def write(name,records):
    with open(OUT/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
def stats(data):
    cm=Counter(d['err'] for d in data)
    return dict(N=len(data),wins=cm['ok'],success=100*cm['ok']/len(data),
        legal=100*sum(d['valid'] for d in data)/max(1,sum(d['steps'] for d in data)),
        progress=100*mean(d['progress'] for d in data),
        length=mean(len(d['a'])-int(d['a'][-1]==EOS) for d in data),
        cycle=100*mean(d['cycles']>0 for d in data))
def cold_test():
    row=dict(s=[0,1,2,3],g=[[0,1]])
    tests=[]
    for n in [0,1,3,7]:
        for finish in [True,False]:
            act=[0,4]*n+(expert(row) if finish else [EOS])
            d=play(row,act)
            tests.append(dict(reopen=n,ok=d['ok'],cycles=d['cycles'],**{k:score(d,k) for k in MODES}))
    write('loops',tests)
def main():
    OUT.mkdir(exist_ok=True)
    cold_test()
    results=[]; details=[]; curves=[]; trainings=[]; matched=[]; examples={}
    groups={}; allrows={}
    for name in BASE+[m+'_'+str(s) for m in MODES for s in SEEDS]:
        mode,_,seed=name.partition('_')
        path=ROOT/name
        data=[]
        for split in ['test','long']:
            logs=lines(ROOT/f'{name}_{split}.jsonl' if not seed else path/(split+'.jsonl'))
            assert sorted(prompt(d) for d in logs)==sorted(prompt(r) for r in read(split))
            for d in logs:
                assert all(v==d[k] for k,v in play(d,d['a']).items())
            data+=logs
        allrows[name]=data
        assert [prompt(d) for d in data]==[prompt(d) for d in allrows['base']]
        for ns,label in [([1],'one'),([2],'two'),([1,2],'id'),([3],'long')]:
            subset=[d for d in data if d['n'] in ns]
            results.append(dict(method=mode,seed=seed,split=label,**stats(subset)))
            for err,count in Counter(d['err'] for d in subset).items():
                details.append(dict(method=mode,seed=seed,split=label,error=err,count=count))
        if not seed:continue
        assert (path/'done').exists()
        c=lines(path/'curve.jsonl')
        y=lines(path/'rollouts.jsonl')
        assert len(y)==len(c)==48
        train_set={prompt(t) for t in read('rl')}
        for d,z in zip(c,y):
            assert all(math.isfinite(v) for v in d.values())
            assert len(z['rows'])==8 and len(z['actions'])==len(z['rewards'])==64
            assert all(prompt(t) in train_set for t in z['rows'])
            assert groups.setdefault((seed,z['step']),z['rows'])==z['rows']
            p=[play(z['rows'][j//8],a) for j,a in enumerate(z['actions'])]
            assert [score(a,mode) for a in p]==z['rewards']
            assert mean(a['ok'] for a in p)==d['success']
            assert sum(a['cycles'] for a in p)==d['cycles']
            zero=mean(len(set(z['rewards'][j:j+8]))==1 for j in range(0,64,8))
            assert abs(d['zero']-zero)<1e-6
            curves.append(dict(method=mode,seed=seed,**d))
            if mode=='sparse':
                # Paired counterfactual scores on the exact same sampled plans.
                for j in range(0,64,8):
                    subset=p[j:j+8]
                    matched.append(dict(seed=seed,step=d['step'],n=d['n'],
                        failed=int(not any(a['ok'] for a in subset)),
                        **{k:int(len({score(a,k) for a in subset})==1) for k in MODES}))
        trainings.append(dict(method=mode,seed=seed,sec=c[-1]['secs'],gib=max(d['gib'] for d in c),
           zero=100*mean(d['zero'] for d in c),kl=mean(d['kl'] for d in c),
           clip=mean(d['clip'] for d in c),gradmax=max(d['grad'] for d in c),
           success_start=100*mean(d['success'] for d in c[:8]),success_end=100*mean(d['success'] for d in c[-8:]),
           cycle_steps=sum(d['cycles'] for d in c)))
    summary=[]
    for mode in BASE+MODES:
        item=dict(method=mode)
        for split in ['one','two','id','long']:
            ss=[r for r in results if r['method']==mode and r['split']==split]
            for field in ['success','legal','progress','length','cycle']:
                v=[r[field] for r in ss]
                item[split+'_'+field]=mean(v)
                item[split+'_'+field+'_sd']=stdev(v) if len(v)>1 else ''
        summary.append(item)
        print(mode,*(round(item[k+'_success'],2) for k in ['one','two','id','long']))
    for k in ['id','long']:
        pairs=[]
        for a,b in [('process','sparse'),('guard','process'),('guard','sparse')]:
            for s in SEEDS:
                x=allrows[f'{a}_{s}'];y=allrows[f'{b}_{s}']
                dif=[i['ok']-j['ok'] for i,j in zip(x,y) if (i['n']==3)==(k=='long')]
                pairs.append(dict(a=a,b=b,seed=s,wins=dif.count(1),losses=dif.count(-1),tie=dif.count(0),pp=100*mean(dif)))
        write('paired_'+k,pairs)
    for tag,cond in [('improved',lambda d:d['sft']['ok']==0 and d['sparse_11']['ok']==1),
                     ('long_failure',lambda d:d['sft']['n']==3 and d['continued']['ok'] and not d['guard_11']['ok']),
                     ('disagree',lambda d:d['process_11']['ok']!=d['guard_11']['ok'])]:
        for i in range(len(allrows['base'])):
            tmp={k:rows[i] for k,rows in allrows.items()}
            if cond(tmp):
                examples[tag]=tmp;break
    (OUT/'examples.json').write_text(json.dumps(examples,indent=2))
    for name,rr in [('per_seed',results),('summary',summary),('errors',details),('training',trainings),
                    ('curves',curves),('matched_zero',matched)]:write(name,rr)
    print('Passed: 13824 greedy plans, 27648 online samples. No missing or mismatched scores.')
if __name__=='__main__':main()
