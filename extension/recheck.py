"""Regenerate a saved checkpoint's predictions without training or overwriting any logs."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from extension.audit import keys, path_for, lines, SEGMENT, SINGLE
from extension.train import MODEL, SFT, Policy, evaluate, fingerprint, OUT
from extension.controls import segmented
from extension.static_control import static_test

def main():
    options={path_for(m,s).name:(m,s) for m,s in keys()}
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',choices=list(options),default='process_11')
    args=parser.parse_args()
    method,seed=options[args.run]
    source=path_for(method,seed)
    cfg=json.loads((OUT/'config.json').read_text())
    if fingerprint(Path(MODEL)/'model.safetensors')!=cfg['model_sha256']:
        raise RuntimeError('Base model differs from the archived model.')
    adapter=source/'adapter.pt' if seed else Path(SFT) if method=='sft24' else Path(SFT).with_name('warm48.pt')
    if not seed:
        assert fingerprint(adapter)==json.loads((source/'source.json').read_text())['sha256']
    model=Policy(42,MODEL)
    model.load(adapter)
    trials=[(evaluate,'eval.jsonl')]
    if method in SEGMENT+SINGLE:
        trials.extend([(segmented,'segments.jsonl'),(static_test,'static.jsonl')])
    differences=0
    with TemporaryDirectory(prefix='planning-check-') as tmp:
        for run,name in trials:
            run(model,Path(tmp))
            actual,recorded=lines(Path(tmp)/name),lines(source/name)
            assert len(actual)==len(recorded)
            diff=sum(a!=b for a,b in zip(actual,recorded))
            print(name,'different records',diff,'of',len(actual))
            differences+=diff
    if differences:
        raise SystemExit('Predictions differ. Verify hardware, library versions and checkpoint.')
    print('All predictions matched',args.run)

if __name__=='__main__':
    main()
