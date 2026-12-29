"""CPU equivalence test for shared prefill, not a model-performance experiment."""
import json
from types import SimpleNamespace
import torch
from transformers import Qwen2Config, Qwen2Model
from extension.train import scores, TEMP, GROUP, ROOT

def check():
    torch.set_num_threads(2)
    torch.manual_seed(917)
    c=Qwen2Config(hidden_size=32, intermediate_size=80, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, vocab_size=64)
    net=Qwen2Model(c).eval()
    m=SimpleNamespace(net=net,head=torch.randn(17,32)/6,ids=torch.arange(17))
    x=torch.randint(0,64,(3,13))
    y=torch.randint(0,17,(3*GROUP,11))
    weights=torch.randn_like(y,dtype=torch.float32)/y.numel()
    params=list(net.parameters())
    shared=scores(m,x,y)
    g1=torch.autograd.grad((shared*weights).sum(),params)
    inputs=torch.cat([x.repeat_interleave(GROUP,dim=0),m.ids[y[:,:-1]]],1)
    states=net(input_ids=inputs,use_cache=False).last_hidden_state[:,x.shape[1]-1:]
    gold=((states@m.head.T)/TEMP).log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
    g2=torch.autograd.grad((gold*weights).sum(),params)
    out={'logp_max_abs':float((shared-gold).detach().abs().max()),
         'grad_max_abs':max(float((a-b).abs().max()) for a,b in zip(g1,g2)),
         'tensors':len(params),'torch':torch.__version__}
    assert out['logp_max_abs']<1e-5 and out['grad_max_abs']<1e-5,out
    print(out)
    return out
if __name__=='__main__':
    out=check()
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results'/'cache_test.json').write_text(json.dumps(out,indent=2))
