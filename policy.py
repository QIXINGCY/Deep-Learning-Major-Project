import json, math, random, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen2ForCausalLM, DynamicCache
from world import *
from functools import lru_cache

class Adapter(nn.Module):
    def __init__(self, base, rank=16):
        super().__init__()
        self.base=base
        self.down=nn.Parameter(torch.empty(rank,base.in_features,device='cuda'))
        self.up=nn.Parameter(torch.zeros(base.out_features,rank,device='cuda'))
        nn.init.kaiming_uniform_(self.down,a=math.sqrt(5))
    def forward(self,x):
        a=F.linear(x,self.down.to(x.dtype))
        return self.base(x)+F.linear(a,self.up.to(x.dtype))*2

class Policy:
    def __init__(self,seed,model_dir='model'):
        torch.set_num_threads(2)
        torch.manual_seed(seed)
        self.tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
        m=Qwen2ForCausalLM.from_pretrained(model_dir,torch_dtype=torch.bfloat16,
                 local_files_only=True,attn_implementation='sdpa').to('cuda').eval()
        m.requires_grad_(False)
        self.net=m.model
        ids=[self.tok.encode(' '+w,add_special_tokens=False) for w in VOCAB]
        assert all(len(i)==1 for i in ids)
        self.ids=torch.tensor(ids,device='cuda').flatten()
        self.head=m.lm_head.weight[self.ids].contiguous()
        for layer in self.net.layers:
            for k in ['q_proj','v_proj','o_proj']:
                setattr(layer.self_attn,k,Adapter(getattr(layer.self_attn,k)))
        self.params={k:v for k,v in self.net.named_parameters() if v.requires_grad}
        print('Trainable:',sum(p.numel() for p in self.params.values()),flush=True)
    def save(self,name):
        torch.save({k:p.detach().cpu() for k,p in self.params.items()},name)
    @torch.no_grad()
    def load(self,name):
        w=torch.load(name,weights_only=True,map_location='cpu')
        assert set(w)==set(self.params)
        for k,p in self.params.items():p.copy_(w[k])
    @lru_cache(maxsize=10000)
    def encode(self,text):
        encoded = self.tok.apply_chat_template([dict(role='user',content=text)],add_generation_prompt=True)
        return encoded if isinstance(encoded,list) else encoded['input_ids']
    def inputs(self,rows):
        return torch.tensor([self.encode(prompt(r)) for r in rows],device='cuda')
    def logits(self,x,y):
        ids=torch.cat([x,self.ids[y[:,:-1]]],1)
        states=self.net(input_ids=ids,use_cache=False).last_hidden_state[:,x.shape[1]-1:]
        return F.linear(states,self.head).float()
    @torch.no_grad()
    def roll(self,x,horizon,temp=0):
        cache=DynamicCache()
        ys=[]
        for j in range(horizon):
            states=self.net(input_ids=x,use_cache=True,past_key_values=cache)
            logits=F.linear(states.last_hidden_state[:,-1],self.head).float()
            if temp:
                # Gumbel-max draw from softmax, independent across rows
                y=(logits/temp-torch.empty_like(logits).exponential_().log()).argmax(-1)
            else:y=logits.argmax(-1)
            ys.append(y)
            x=self.ids[y].unsqueeze(1)
        return torch.stack(ys,1)

def maskfor(y):
    flag=y.eq(EOS).int()
    return (flag.cumsum(1)-flag==0).float()

def trim(a):
    return a[:a.index(EOS)+1] if EOS in a else a

def batches(rows,size):
    for n in (1,2,3):
        group=[r for r in rows if len(r['g'])==n]
        for i in range(0,len(group),size):yield group[i:i+size]

def evaluate(m,split,path=None):
    rows=read(split)
    logs=[]
    for batch in batches(rows,192):
        y=m.roll(m.inputs(batch),22).tolist()
        for row,a in zip(batch,y):
            a=trim(a)
            logs.append(dict(**row,a=a,**play(row,a)))
    if path:
        with open(path,'w') as f:
            for d in logs: print(json.dumps(d),file=f)
    result={n:round(sum(d['ok'] for d in logs if d['n']==n)/sum(d['n']==n for d in logs),4)
            for n in sorted(set(d['n'] for d in logs))}
    print(split,result,flush=True)
    return sum(d['ok'] for d in logs)/len(logs)

def timed():
    torch.cuda.synchronize()
    return time.perf_counter()
def peak():
    return round(torch.cuda.max_memory_allocated()/2**30,3)

def sft():
    out=Path('runs')
    out.mkdir(exist_ok=True)
    m=Policy(42)
    for split in ['test','long']:evaluate(m,split,out/f'base_{split}.jsonl')
    rows=read('sft')
    rng=random.Random(42)
    opt=torch.optim.AdamW(m.params.values(),lr=0.0004,fused=True)
    torch.cuda.reset_peak_memory_stats()
    log=[]
    elapsed=0
    # Choose a capable, non-saturated starting policy by development performance only.
    for epoch in range(3):
        rng.shuffle(rows)
        chunks=list(batches(rows,32))
        rng.shuffle(chunks)
        for batch in chunks:
            start=timed()
            x=m.inputs(batch)
            y=torch.tensor([expert(r) for r in batch],device='cuda')
            logits=m.logits(x,y)
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(list(m.params.values()),1.,error_if_nonfinite=True)
            opt.step()
            elapsed+=timed()-start
            step=len(log)+1
            d=dict(step=step,loss=loss.item(),grad=grad.item(),secs=elapsed,gib=peak())
            log.append(d)
            if step%12==0: print(d,flush=True)
            if step%24==0:
                m.save(out/f'warm{step}.pt')
                d['dev']=evaluate(m,'dev')
                (out/'sft.json').write_text(json.dumps(log))
                if d['dev']>=0.9: break
        if log[-1].get('dev',0)>=0.9:break
    candidates=[d for d in log if 'dev' in d]
    choice=min(candidates,key=lambda d:abs(d['dev']-.70))
    print('Selected:',choice,flush=True)
    m.load(out/('warm%d.pt'%choice['step']))
    m.save(out/'sft.pt')
    (out/'chosen.json').write_text(json.dumps(choice))
    for split in ['test','long']:evaluate(m,split,out/f'sft_{split}.jsonl')

if __name__=='__main__':sft()
