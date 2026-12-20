"""Online, completion-averaged clipped GRPO with a fixed warm-start reference."""
import argparse
from policy import *

def logp(m,x,y,temp):
    return F.log_softmax(m.logits(x,y)/temp,-1).gather(2,y.unsqueeze(2)).squeeze(2)

def train(m,ref,mode,seed,steps=48,group=8,bs=8,temp=1.35,lr=2.e-5,beta=.04):
    run=Path('runs')/(mode+'_'+str(seed))
    run.mkdir(exist_ok=True)
    (run/'config.json').write_text(json.dumps(dict(mode=mode,seed=seed,steps=steps,group=group,
                       bs=bs,temp=temp,lr=lr,beta=beta,clip=.2,epochs=2,horizon=22)))
    m.load('runs/sft.pt')
    opt=torch.optim.AdamW(m.params.values(),lr=lr,fused=True)
    torch.manual_seed(seed)
    rng=random.Random(seed)
    rows=read('rl')
    rng.shuffle(rows)
    pool={n:[r for r in rows if len(r['g'])==n] for n in [1,2]}
    torch.cuda.reset_peak_memory_stats()
    elapsed=0.
    with open(run/'curve.jsonl','w') as f, open(run/'rollouts.jsonl','w') as samples:
        for i in range(steps):
            start=timed()
            n=1+i%2
            batch=[pool[n].pop() for _ in range(bs)]
            x=m.inputs(batch).repeat_interleave(group,dim=0)
            y=m.roll(x,22,temp)
            actions=[trim(a) for a in y.tolist()]
            y=y[:,:max(map(len,actions))].contiguous()
            mask=maskfor(y)
            stats=[play(batch[j//group],a) for j,a in enumerate(actions)]
            rewards=[score(d,mode) for d in stats]
            rew=torch.tensor(rewards,device='cuda').view(bs,group)
            std=rew.std(1,unbiased=False,keepdim=True)
            adv=((rew-rew.mean(1,keepdim=True))/(std+1e-6)).reshape(-1,1)
            with torch.no_grad():
                frozen=logp(ref,x,y,temp)
            for epoch in range(2):
                lp=logp(m,x,y,temp)
                if epoch==0:old=lp.detach()
                ratio=(lp-old).exp()
                z=frozen-lp
                kl=z.exp()-z-1.
                surrogate=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
                def avg(a):return ((a*mask).sum(1)/mask.sum(1)).mean()
                loss=avg(beta*kl-surrogate)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(list(m.params.values()),1.,error_if_nonfinite=True)
                opt.step()
            elapsed+=timed()-start
            d=dict(step=i+1,n=n,secs=elapsed,gib=peak(),reward=rew.mean().item(),
                   zero=(std==0).float().mean().item(),success=sum(a['ok'] for a in stats)/len(stats),
                   loss=loss.item(),kl=avg(kl).item(),clip=avg(((ratio-1).abs()>.2).float()).item(),
                   grad=grad.item(),cycles=sum(a['cycles'] for a in stats))
            print(json.dumps(d),file=f,flush=True)
            print(json.dumps(dict(step=i+1,rows=batch,actions=actions,rewards=rewards)),file=samples,flush=True)
            if i%8==7 or i==0:print(mode,seed,d,flush=True)
    m.save(run/'adapter.pt')
    for split in ['test','long']:evaluate(m,split,run/(split+'.jsonl'))
    (run/'done').touch()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    ap.add_argument('--modes',nargs='+',default=['sparse','process','guard'])
    ap.add_argument('--steps',type=int,default=48)
    a=ap.parse_args()
    ref=Policy(42)
    ref.load('runs/sft.pt')
    ref.net.requires_grad_(False)
    m=Policy(42)
    if 11 in a.seeds and Path('runs/warm48.pt').exists():
        m.load('runs/warm48.pt')
        for split in ['test','long']:evaluate(m,split,Path('runs')/f'continued_{split}.jsonl')
    for seed in a.seeds:
        for mode in a.modes:
            if not (Path('runs')/(mode+'_'+str(seed))/'done').exists():
                train(m,ref,mode,seed,a.steps)
