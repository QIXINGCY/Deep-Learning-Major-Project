"""Extra controls: prompt-matched SFT and single-goal composition at test time."""
from pathlib import Path
import json
import torch
import torch.nn.functional as F
from extension.protocol import schedule, pools, SEEDS, CAP, combine
from world import play, expert
from extension.train import OUT, MODEL, SFT, Policy, trim, chunks, timed, peak, evaluate, fingerprint

def supervised(model,seed,path):
    """Use the exact same 192 prompts and order as process, but one expert answer each."""
    model.load(SFT)
    torch.manual_seed(seed)
    opt=torch.optim.AdamW(model.params.values(),lr=4e-4,fused=True)
    torch.cuda.reset_peak_memory_stats()
    elapsed=0.
    with open(path/'train.jsonl','w') as f:
        for step,rows in enumerate(schedule(seed,'process'),1):
            t=timed()
            y=torch.tensor([expert(r) for r in rows],device='cuda')
            pred=model.logits(model.inputs(rows),y)
            loss=F.cross_entropy(pred.flatten(0,1),y.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(list(model.params.values()),1.,error_if_nonfinite=True)
            opt.step()
            elapsed+=timed()-t
            print(json.dumps(dict(step=step,rows=rows,secs=elapsed,loss=loss.item(),
                                  grad=grad.item(),gib=peak())),file=f)
    model.save(path/'adapter.pt')

def segmented(model,path):
    """One goal per call. A failed component terminates its parent. No retries."""
    rows=pools()[1][4]
    cur=[d['s'].copy() for d in rows]
    parts=[[] for _ in rows]
    live=list(range(len(rows)))
    t=timed()
    for j in range(4):
        nxt=[]
        for batch in chunks(live,96):
            sub=[dict(s=cur[i],g=[rows[i]['g'][j]]) for i in batch]
            seq=model.roll(model.inputs(sub),CAP//4).tolist()
            for i,r,ys in zip(batch,sub,seq):
                a=trim(ys)
                parts[i].append(a)
                if play(r,a)['ok']:
                    # Simulator proved all other items unchanged, hand empty, all lids shut.
                    item,target=r['g'][0]
                    cur[i][item]=target
                    nxt.append(i)
        live=nxt
    elapsed=timed()-t
    wins=0
    with open(path/'segments.jsonl','w') as f:
        for row,p in zip(rows,parts):
            ok=int(combine(row,p))
            wins+=ok
            print(json.dumps(dict(**row,parts=p,ok=ok)),file=f)
    assert wins==len(live)
    (path/'segment_time.json').write_text(json.dumps(dict(seconds=elapsed,attempts=sum(map(len,parts)))))
    print(path,'4x7',wins,round(elapsed,2),flush=True)

def main():
    model=Policy(42,MODEL)
    config=json.loads((OUT/'config.json').read_text())
    assert fingerprint(SFT)==config['sft_sha256']
    assert fingerprint(Path(MODEL)/'model.safetensors')==config['model_sha256']
    for name,init in [('sft24',SFT),('sft48',Path(SFT).with_name('warm48.pt'))]:
        path=OUT/name
        path.mkdir(exist_ok=True)
        if (path/'done').exists():continue
        model.load(init)
        (path/'source.json').write_text(json.dumps(dict(sha256=fingerprint(init))))
        evaluate(model,path)
        segmented(model,path)
        (path/'done').touch()
    for seed in SEEDS:
        path=OUT/f'supervised_{seed}'
        path.mkdir(exist_ok=True)
        if not (path/'done').exists():
            supervised(model,seed,path)
            evaluate(model,path)
            segmented(model,path)
            (path/'done').touch()
        for mode in ['process','both','course']:
            path=OUT/f'{mode}_{seed}'
            assert (path/'done').exists()
            if (path/'segment_time.json').exists():continue
            model.load(path/'adapter.pt')
            segmented(model,path)
if __name__=='__main__':main()
