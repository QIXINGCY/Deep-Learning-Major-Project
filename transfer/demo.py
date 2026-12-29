"""Build a compact, offline replay of the three views of each four-object task."""
import json
from pathlib import Path

from transfer.protocol import ARMS, CAP, COUNT, ROOT, RUNS, SEEDS, VIEWS, dataset
from world import EOS, play

ORDERS = ('four', 'reverse', 'random')
SYMBOLS = '0123456789abcdefg'


def read_checkpoint(path, expected):
    """Check task alignment and simulator verdicts before storing any predictions."""
    groups = {view: [] for view in VIEWS}
    with path.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            source = f'{path}, line {line_no}'
            record = json.loads(line)
            view = record['view']
            group = groups[view]
            if len(group) >= COUNT:
                raise ValueError(f'Extra {view} record at {source}')
            task = expected[view][len(group)]
            if (task['s'], task['g']) != (record['s'], record['g']):
                raise ValueError(f'Misaligned {view} task at {source}')
            actions = record['a']
            if (not 0 < len(actions) <= CAP or EOS in actions[:-1]
                    or any(type(i) is not int or not 0 <= i <= EOS for i in actions)):
                raise ValueError(f'Invalid prediction at {source}')
            verdict = play(task, actions)
            if any(record[k] != v for k, v in verdict.items()):
                raise ValueError(f'Simulator mismatch at {source}')
            # One character per token. Include the offending token or END, and keep
            # the remaining tokens for showing exactly what was never executed.
            stop = verdict['steps'] if verdict['steps'] > verdict['valid'] else len(actions)
            group.append([''.join(SYMBOLS[i] for i in actions), verdict['err'], stop])
    if any(len(group) != COUNT for group in groups.values()):
        raise ValueError(f'Incomplete evaluations in {path}')
    return list(zip(*(groups[view] for view in ORDERS)))


def build(output=None, *, arms=ARMS, seeds=SEEDS):
    target = ROOT / 'order.html' if output is None else Path(output)
    if target.resolve() == (ROOT / 'order.html').resolve() and (arms != ARMS or seeds != SEEDS):
        raise ValueError('The distribution requires every arm and seed.')
    tasks = dataset()[1]
    rows = []
    for a, b, c in zip(*(tasks[view] for view in ORDERS)):
        order = [i for i, _ in c['g']]
        if (a['s'] != b['s'] or a['s'] != c['s'] or a['g'] != b['g'][::-1]
                or a['g'] != sorted(c['g']) or order in ([0,1,2,3], [3,2,1,0])
                or [i for i, _ in a['g']] != list(range(4))):
            raise ValueError('Order comparison must preserve the underlying task.')
        rows.append([a['s'], [t for _, t in a['g']], order])
    if len(rows) != COUNT or not arms or not seeds:
        raise ValueError('No complete comparison to display.')
    runs = {arm: {seed: read_checkpoint(RUNS / f'{arm}_{seed}' / 'eval.jsonl', tasks)
                  for seed in seeds} for arm in arms}
    data = json.dumps(dict(rows=rows, runs=runs, cap=CAP), separators=(',', ':'))
    template = (ROOT / 'demo.template.html').read_text(encoding='utf-8')
    if template.count('__DATA__') != 1:
        raise ValueError('Invalid demo template.')
    target.write_text(template.replace('__DATA__', data), encoding='utf-8')
    print(target.name, len(arms) * len(seeds) * COUNT * len(ORDERS),
          'four-object plans,', target.stat().st_size, 'bytes')


if __name__ == '__main__':
    build()
