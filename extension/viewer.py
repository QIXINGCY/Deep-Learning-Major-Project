"""Build a standalone, read-only comparison from audited four-goal evaluation records."""
import json
from pathlib import Path
from extension.audit import SEGMENT, SINGLE, SEEDS, lines, path_for, ROOT
from extension.protocol import pools, combine
from world import play, EOS

def trace(row,parts,seg):
    out=[]
    pos=list(row['s'])
    for j,a in enumerate(parts):
        single={'s':pos,'g':[row['g'][j]]} if seg else row
        verdict=play(single,a)
        used=verdict['steps']+int(verdict['valid']==verdict['steps'] and a[-1]==EOS)
        out.append([a,used,verdict['err']])
        if not verdict['ok']:break
        if seg:
            i,t=row['g'][j]
            pos[i]=t
    return out

def build():
    rows=pools()[1][4]
    payload={'rows':rows,'methods':{}}
    for m in SEGMENT+SINGLE:
        payload['methods'][m]={}
        for seed in SEEDS if m in SEGMENT else (0,):
            folder=path_for(m,seed)
            a=[d for d in lines(folder/'eval.jsonl') if d['n']==4]
            b=lines(folder/'segments.jsonl')
            assert len(a)==len(b)==len(rows)
            saved=[]
            for d,e,r in zip(a,b,rows):
                assert r['s']==d['s']==e['s'] and r['g']==d['g']==e['g']
                u=trace(r,[d['a']],False)
                v=trace(r,e['parts'],True)
                assert d['ok']==int(u[-1][2]=='ok')
                assert e['ok']==int(combine(r,e['parts']))==int(len(v)==4 and v[-1][2]=='ok')
                saved.append([u,v])
            payload['methods'][m][str(seed)]=saved
    text=(ROOT/'viewer.template.html').read_text(encoding='utf8')
    target=ROOT/'compare.html'
    target.write_text(text.replace('__RECORDS__',json.dumps(payload,separators=(',',':'))),encoding='utf8')
    print(target.name, target.stat().st_size, 'bytes')

if __name__=='__main__':build()
