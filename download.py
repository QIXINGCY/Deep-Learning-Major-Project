"""Download and verify the exact model files in manifest.json. Run from project root."""
import hashlib,json,subprocess,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def checksum(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
    return h.hexdigest()
def fetch(f):
    n=f['Name']
    if n not in ['config.json','tokenizer.json','tokenizer_config.json','model.safetensors',
                 'generation_config.json','LICENSE','vocab.json','merges.txt']:return
    p=Path('model')/n
    if p.exists() and checksum(p)==f['Sha256']:return
    tmp=p.with_suffix(p.suffix+'.part')
    url='https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct/resolve/master/'+n
    subprocess.run(['curl','-fsSL','--max-time','600','--retry','2','-o',str(tmp),url],check=True)
    if checksum(tmp)!=f['Sha256']:raise ValueError('Model file hash mismatch: '+n)
    os.replace(tmp,p)
    print(n,'OK')
if __name__=='__main__':
    Path('model').mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,json.load(open('manifest.json'))['Data']['Files']))
