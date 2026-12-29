"""Re-generate all views for a chosen adapter in a temporary directory."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from extension.train import MODEL,Policy,fingerprint
from transfer.protocol import ARMS,SEEDS,RUNS,init_path
from transfer.train import evaluate
from transfer.audit import validate

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',choices=ARMS,default='binary')
    parser.add_argument('--seed',type=int,choices=SEEDS,default=11)
    args=parser.parse_args()
    folder=RUNS/f'{args.arm}_{args.seed}'
    adapter=init_path(args.seed) if args.arm=='start' else folder/'adapter.pt'
    if fingerprint(adapter)!=json.loads((folder/'done').read_text())['sha256']:
        raise ValueError('Adapter differs from the archived experiment')
    if fingerprint(Path(MODEL)/'model.safetensors')!=json.loads((RUNS/'config.json').read_text())['model']:
        raise ValueError('Main model does not match')
    model=Policy(42,MODEL)
    model.load(adapter)
    recorded=validate(folder)
    mismatch=0
    with TemporaryDirectory(prefix='transfer-') as dest:
        evaluate(model,Path(dest))
        new=validate(Path(dest))
        for v in recorded:
            num=sum(a!=b for a,b in zip(new[v],recorded[v]))
            print(v,'different predictions',num,'of',len(new[v]))
            mismatch+=num
    if mismatch:
        raise SystemExit('Some records differ. Check device, library versions and adapter.')
    print('Matched all predictions:',folder.name)

if __name__=='__main__':main()
