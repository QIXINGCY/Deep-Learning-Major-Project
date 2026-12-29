"""Post-hoc test: decompose goals without using feedback for subsequent prompts."""
import json
from pathlib import Path
from extension.train import OUT, SFT, MODEL, Policy, timed, trim, chunks, fingerprint
from extension.audit import SEGMENT, SINGLE, keys, path_for
from extension.protocol import pools, CAP, combine

def static_test(model, folder):
    rows = pools()[1][4]
    answers = [[] for _ in rows]
    t = timed()
    for j in range(4):
        # Retain initial state on all four queries, even if an earlier prediction failed.
        for batch in chunks(list(range(len(rows))), 96):
            sub = [dict(s=rows[i]['s'], g=[rows[i]['g'][j]]) for i in batch]
            pred = model.roll(model.inputs(sub), CAP//4).tolist()
            for i, a in zip(batch,pred):
                answers[i].append(trim(a))
    elapsed = timed()-t
    logs = [dict(**r, parts=p, ok=int(combine(r,p))) for r,p in zip(rows,answers)]
    with (folder/'static.jsonl').open('w',encoding='utf8') as f:
        for d in logs:
            print(json.dumps(d), file=f)
    (folder/'static_time.json').write_text(json.dumps(dict(seconds=elapsed,attempts=len(rows)*4)))
    print(folder.name,'frozen-state',sum(r['ok'] for r in logs), round(elapsed,2), flush=True)

def main():
    cfg = json.loads((OUT/'config.json').read_text())
    assert fingerprint(SFT)==cfg['sft_sha256']
    assert fingerprint(Path(MODEL)/'model.safetensors')==cfg['model_sha256']
    model=Policy(42,MODEL)
    for m, seed in keys():
        if m not in SEGMENT+SINGLE:
            continue
        folder=path_for(m,seed)
        assert (folder/'segment_time.json').exists()
        if (folder/'static_time.json').exists():
            continue
        adapter=folder/'adapter.pt' if seed else Path(SFT) if m=='sft24' else Path(SFT).with_name('warm48.pt')
        if not seed:
            assert fingerprint(adapter)==json.loads((folder/'source.json').read_text())['sha256']
        model.load(adapter)
        static_test(model,folder)

if __name__=='__main__':
    main()
