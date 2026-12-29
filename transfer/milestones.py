"""Diagnose four-goal progress from the archived one-shot predictions only.

k1 to k4 count tasks which visited a closed-lid, empty-hand state with
exactly k requested objects at their destinations and all others back at
their starting positions. Order is unrestricted. Each k counts at most
once per task, even if the policy later undoes a move or fails. These are
separate events: a policy keeping lids open may skip a smaller k entirely.
Only wins requires the original output to terminate successfully.
"""
import csv
import json
from itertools import combinations
from pathlib import Path

from world import EOS, play, prompt


ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent / "extension" / "runs"
SEEDS = (11, 22, 33, 44, 55)
METHODS = ("process", "supervised")
METRICS = ("total", "k1", "k2", "k3", "k4", "wins")


def milestones(row, actions):
    """Return the set of reached k values and the original task success flag."""
    goals = row["g"]
    if (len(goals) != 4 or len({i for i, _ in goals}) != 4
            or any(row["s"][i] == dest for i, dest in goals)):
        raise ValueError("Expected four distinct items with nontrivial moves")
    verdict = play(row, actions)
    reached = set()
    # valid counts actions strictly before the first illegal action or END.
    # Append a hypothetical END only to query the verifier at this prefix.
    for stop in range(1, verdict["valid"] + 1):
        prefix = list(actions[:stop]) + [EOS]
        k = round(4 * play(row, prefix)["progress"])
        if not k or k in reached:
            continue
        for subset in combinations(goals, k):
            # The verifier also enforces unchanged positions outside subset.
            if play({"s": row["s"], "g": subset}, prefix)["ok"]:
                reached.add(k)
                break
    return reached, verdict["ok"]


def summarize(method, seed, rows):
    counts = dict(method=method, seed=seed, **dict.fromkeys(METRICS, 0))
    for row in rows:
        reached, win = milestones(row, row["a"])
        if win != row["ok"]:
            raise ValueError(f"Recorded result mismatch in {method}_{seed}")
        counts["total"] += 1
        counts["wins"] += win
        for k in reached:
            counts[f"k{k}"] += 1
    return counts


def main():
    records = []
    expected = None
    for method in METHODS:
        for seed in SEEDS:
            path = RUNS / f"{method}_{seed}" / "eval.jsonl"
            with path.open(encoding="utf-8") as f:
                rows = [row for row in map(json.loads, f) if len(row["g"]) == 4]
            tasks = {prompt(r) for r in rows}
            if expected is None:
                expected = tasks
            if tasks != expected or len(tasks) != 192 or len(rows) != len(tasks):
                raise ValueError(f"Expected the same 192 distinct tasks in {path}")
            records.append(summarize(method, seed, rows))
    output = ROOT / "results" / "milestones.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for method in METHODS:
        group = [r for r in records if r["method"] == method]
        print(method, {key: sum(r[key] for r in group) for key in METRICS})


if __name__ == "__main__":
    main()
