"""Two non-neural controls using only demonstrations from the SFT-24 prefix.

The compositional control knows which fields represent objects and bins and
assumes each requested item moves once. Only the two builders reconstruct
training labels. Inference uses the supplied tables, with no oracle fallback.
"""
import world
from extension.audit import warm_rows


def build_table():
    """Map (item, source, destination) to a single demonstrated move without END."""
    table = {}
    for row in warm_rows(24):
        if len(row["g"]) != 1:
            continue
        item, dest = row["g"][0]
        key = (item, row["s"][item], dest)
        actions = world.expert(row)
        if actions[-1] != world.EOS or not world.play(row, actions)["ok"]:
            raise ValueError(f"Invalid training demonstration for {key}")
        move = tuple(actions[:-1])
        if table.setdefault(key, move) != move:
            raise ValueError(f"Conflicting training demonstrations for {key}")
    return table


def predict(table, row):
    """Follow input goal order. A missing move yields an empty, failed plan."""
    actions = []
    for item, dest in row["g"]:
        move = table.get((item, row["s"][item], dest))
        if move is None:
            return []
        actions.extend(move)
    return actions + [world.EOS]


def build_exact():
    """Memorize complete prompts and answers for all tasks shown up to step 24."""
    return {world.prompt(row): tuple(world.expert(row)) for row in warm_rows(24)}


def predict_exact(table, row):
    """Return a copy of the stored plan, or None for an unseen complete prompt."""
    actions = table.get(world.prompt(row))
    return None if actions is None else list(actions)


def evaluate_exact(table, rows):
    """Count all rows in the denominator, including misses and invalid answers."""
    total = hits = wins = 0
    for row in rows:
        total += 1
        actions = predict_exact(table, row)
        if actions is not None:
            hits += 1
            wins += world.play(row, actions)["ok"]
    return dict(total=total, hits=hits, misses=total - hits, wins=wins)
