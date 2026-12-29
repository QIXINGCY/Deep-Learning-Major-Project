"""Paired follow-up on the common SFT checkpoint. Run from the repository root."""
import os, sys, time, math, json, hashlib, argparse
from pathlib import Path
import torch
import transformers
from policy import Policy, trim, maskfor, timed, peak
from extension.protocol import (assess, schedule, pools, GROUP, ROUNDS, BATCH,
                                MODES, SEEDS, CAP, combine)
from world import play, EOS, expert

ROOT = Path("extension")
OUT = ROOT/"runs"
TEMP, BETA, LR = 1.35, .04, 2e-5
SFT = os.getenv('PLAN_SFT','runs/sft.pt')
MODEL = os.getenv('PLAN_MODEL','model')

def fingerprint(path):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
        return h.hexdigest()

def scores(m,x,y):
    # Compute a prompt's differentiable KV prefix once for all samples in its group.
    cache = m.net(input_ids=x[:,:-1],use_cache=True).past_key_values
    cache.batch_repeat_interleave(GROUP)
    tokens = torch.cat([x[:,-1:].repeat_interleave(GROUP,0),m.ids[y[:,:-1]]],1)
    states=m.net(input_ids=tokens,past_key_values=cache,use_cache=True).last_hidden_state
    logits=torch.nn.functional.linear(states,m.head).float()
    return (logits/TEMP).log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)

def objective(m,ref,x,y,mask,adv,opt):
    with torch.no_grad():
        frozen=scores(ref,x,y)
    def avg(t):
        return ((t*mask).sum(1)/mask.sum(1)).mean()
    for sub in range(2):
        opt.zero_grad(set_to_none=True)
        lp=scores(m,x,y)
        if not sub:old=lp.detach()
        ratio=(lp-old).exp()
        z=frozen-lp
        kl=z.exp()-z-1
        loss=avg(BETA*kl-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv))
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(list(m.params.values()),1.,error_if_nonfinite=True)
        opt.step()
    return dict(loss=loss.item(),grad=norm.item(),kl=avg(kl).item(),
                clipped=avg(((ratio-1).abs()>.2).float()).item())

def rollout(m,x,temp,limit=CAP):
    return m.roll(x,limit,temp)

def training(m,ref,mode,seed,dest):
    m.load(SFT)
    torch.manual_seed(seed)
    groups=schedule(seed,mode)
    opt=torch.optim.AdamW(m.params.values(),lr=LR,fused=True)
    torch.cuda.reset_peak_memory_stats()
    elapsed=0
    with open(dest/'train.jsonl','w') as f:
        for step,rows in enumerate(groups,1):
            start=timed()
            x=m.inputs(rows)
            y=rollout(m,x.repeat_interleave(GROUP,dim=0),TEMP)
            acts=[trim(a) for a in y.tolist()]
            info=[assess(rows[i//GROUP],a,mode) for i,a in enumerate(acts)]
            ds,rs,ends,keeps=zip(*info)
            length=max(map(len,acts))
            y=y[:,:length].contiguous()
            keep=torch.tensor(keeps,device='cuda').view(-1,1)
            mask=(torch.arange(length,device='cuda')[None,:]<keep).float()
            rew=torch.tensor(rs,device='cuda').view(BATCH,GROUP)
            std=rew.std(1,unbiased=False,keepdim=True)
            adv=((rew-rew.mean(1,keepdim=True))/(std+1e-6)).reshape(-1,1)
            metrics=objective(m,ref,x,y,mask,adv,opt)
            elapsed+=timed()-start
            metrics.update(step=step,n=len(rows[0]['g']),secs=elapsed,gib=peak(),
                           zero=(std==0).float().mean().item(),
                           success=sum(d['ok'] for d in ds)/len(ds))
            print(json.dumps(dict(**metrics,rows=rows,actions=acts,rewards=rs,keep=keeps)),file=f,flush=True)
            if step==1 or step%6==0:print(mode,seed,step,round(elapsed,2),peak(),metrics['success'],flush=True)
    m.save(dest/'adapter.pt')

def chunks(rows,size):
    for j in range(0,len(rows),size):yield rows[j:j+size]

def evaluate(m,folder):
    start=timed()
    with open(folder/'eval.jsonl','w') as f:
        for n,rows in pools()[1].items():
            wins=0
            for batch in chunks(rows,96):
                ys=rollout(m,m.inputs(batch),0).tolist()
                for row,seq in zip(batch,ys):
                    a=trim(seq)
                    stats=play(row,a)
                    wins+=stats['ok']
                    print(json.dumps(dict(**row,a=a,**stats)),file=f)
            print(folder,n,wins,round(timed()-start,2),flush=True)

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    ap.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    config=dict(model_sha256=fingerprint(Path(MODEL)/'model.safetensors'),
        sft_sha256=fingerprint(SFT),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        transformers=transformers.__version__,python=sys.version.split()[0],
        group=GROUP,batch=BATCH,rounds=ROUNDS,cap=CAP,temp=TEMP,kl=BETA,lr=LR,
        inner_updates=2,clip=.2,seed_list=SEEDS,training_modes=MODES)
    print(config,flush=True)
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    m=Policy(42,MODEL)
    ref=Policy(42,MODEL)
    ref.load(SFT)
    ref.net.requires_grad_(False)
    pools()
    for seed in args.seeds:
        for mode in args.modes:
            folder=OUT/f'{mode}_{seed}'
            if (folder/'done').exists(): continue
            folder.mkdir(exist_ok=True)
            training(m,ref,mode,seed,folder)
            evaluate(m,folder)
            (folder/'done').touch()

if __name__=='__main__':run()
