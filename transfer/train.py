"""Paired study. Run from the project root via python -m transfer.train."""
import json
import sys
import platform
from pathlib import Path
import torch
import torch.nn.functional as F
import transformers
from policy import Policy, peak, trim, timed, maskfor
from world import play, expert
from extension.train import objective, TEMP, LR, BETA, MODEL, fingerprint, chunks
from transfer.protocol import (SEEDS, ARMS, ROOT, RUNS, CAP, COUNT, GROUP, BATCH, ROUNDS,
                               SPLIT_SEED, VIEWS, batches, dataset, grade, init_path)
CE_LR=1e-4
EVAL_BS=96

def train(m,ref,seed,mode,folder):
    supervised=mode in ('ce','shuffle_ce')
    torch.manual_seed(seed)
    opt=torch.optim.AdamW(m.params.values(),lr=CE_LR if supervised else LR, fused=True)
    torch.cuda.reset_peak_memory_stats()
    elapsed=0.
    with (folder/'train.jsonl').open('w') as f:
        for step,rows in enumerate(batches(seed,mode),1):
            t=timed()
            x=m.inputs(rows)
            if supervised:
                y=torch.tensor([expert(r) for r in rows],device='cuda')
                opt.zero_grad(set_to_none=True)
                ce=F.cross_entropy(m.logits(x,y).flatten(0,1),y.flatten())
                ce.backward()
                grad=torch.nn.utils.clip_grad_norm_(list(m.params.values()),1.,error_if_nonfinite=True)
                opt.step()
                log=dict(loss=ce.item(),grad=grad.item())
            else:
                seq=m.roll(x.repeat_interleave(GROUP,dim=0),CAP,TEMP)
                actions=[trim(a) for a in seq.tolist()]
                rewards=[grade(rows[j//GROUP],a,mode) for j,a in enumerate(actions)]
                r=torch.tensor(rewards,dtype=torch.float32,device='cuda').view(BATCH,GROUP)
                sd=r.std(1,unbiased=False,keepdim=True)
                adv=((r-r.mean(1,keepdim=True))/(sd+1e-6)).view(-1,1)
                y=seq[:,:max(map(len,actions))].contiguous()
                log=objective(m,ref,x,y,maskfor(y),adv,opt)
                log.update(actions=actions,rewards=rewards,zero=(sd==0).float().mean().item())
            elapsed+=timed()-t
            log.update(step=step,rows=rows,secs=elapsed,gib=peak())
            print(json.dumps(log),file=f,flush=True)
            if step in (1,6,ROUNDS): print(mode,seed,'step',step,round(elapsed,2),peak(),flush=True)
    m.save(folder/'adapter.pt')

def evaluate(m,folder):
    records=[]
    for view,rows in dataset()[1].items():
        t=timed()
        wins=0
        for batch in chunks(rows,EVAL_BS):
            ys=m.roll(m.inputs(batch),CAP,0).tolist()
            for r,y in zip(batch,ys):
                a=trim(y)
                d=play(r,a)
                records.append(dict(view=view,**r,a=a,**d))
                wins+=d['ok']
        print(folder.name,view,wins,round(timed()-t,2),flush=True)
    with (folder/'eval.jsonl').open('w') as f:
        for d in records: print(json.dumps(d),file=f)

def main():
    RUNS.mkdir(exist_ok=True)
    dataset()
    cfg=dict(torch=torch.__version__,transformers=transformers.__version__,
             python=platform.python_version(),gpu=torch.cuda.get_device_name(),model=fingerprint(Path(MODEL)/'model.safetensors'),
             starts={str(seed):fingerprint(init_path(seed)) for seed in SEEDS},
             split_seed=SPLIT_SEED,seeds=list(SEEDS),arms=list(ARMS),views=list(VIEWS),steps=ROUNDS,
             batch=BATCH,group=GROUP,cap=CAP,eval_count=COUNT,eval_batch=EVAL_BS,
             rl_lr=LR,supervised_lr=CE_LR,beta=BETA,temp=TEMP,updates=2,clip=.2,
             protocol=fingerprint(ROOT/'protocol.py'),training=fingerprint(ROOT/'train.py'))
    assert cfg['model']==json.loads((ROOT.parent/'extension/runs/config.json').read_text())['model_sha256']
    config=RUNS/'config.json'
    if config.exists():
        if json.loads(config.read_text())!=cfg:raise RuntimeError('Use a fresh output folder for new settings')
    else:
        config.write_text(json.dumps(cfg,indent=2))
    print(cfg,flush=True)
    m=Policy(42,MODEL)
    ref=Policy(42,MODEL)
    ref.net.requires_grad_(False)
    for seed in SEEDS:
        ref.load(init_path(seed))
        for mode in ARMS:
            folder=RUNS/f'{mode}_{seed}'
            if (folder/'done').exists():continue
            folder.mkdir(exist_ok=True)
            m.load(init_path(seed))
            if mode!='start':
                train(m,ref,seed,mode,folder)
            evaluate(m,folder)
            stored=init_path(seed) if mode=='start' else folder/'adapter.pt'
            (folder/'done').write_text(json.dumps(dict(sha256=fingerprint(stored),seed=seed,arm=mode)))

if __name__=='__main__': main()
