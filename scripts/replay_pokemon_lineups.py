"""Replay three preview selectors, then evaluate their locked choices on held-out seeds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from random import Random
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.pokemon import dex, lineup

WORKER = Path(__file__).with_suffix(".cjs")
MODES = ("mean", "worstOpening", "lowerQuarter")
METRICS = ("lowerQuarter", "worstOpening", "mean", "actual")


def timestamp(path):
    with path.open() as source:
        return json.loads(next(source))["timestamp_utc"]


def preview(path):
    row = None
    with path.open() as source:
        for record in map(json.loads, source):
            if record["event"] == "decision":
                row = record if record["phase"] == "team_preview" else None
            elif row is not None and record["event"] == "action_result":
                if record["response"].get("accepted") is True:
                    break
                row = None
        else:
            raise ValueError(f"No accepted team preview in {path}")
    call, = [c for c in row["simulator_calls"] if c["input"]["cmd"] == "lineups" and c["status"] == "completed"]
    assert row["evaluation"]["source"] == "simulator", path
    return {"req": call["input"]["req"], "evaluation": row["evaluation"], "action": row["action"]}


def simulate(payload):
    result = subprocess.run(["node", str(WORKER)], input=json.dumps(payload), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def names(team):
    return [dex.to_id(mon["set"]["species"]) for mon in team]


def submitted(action):
    leads = [dex.to_id(s) for s in action["leads"]]
    return leads + [dex.to_id(s) for s in action["bring"] if dex.to_id(s) not in leads]


def select(seat):
    req, log = seat["req"], seat["evaluation"]
    result = simulate({"stage": "select", "req": req, "rollouts": log["rollouts"]})
    means = result["values"]
    picks = {"mean": max(range(len(means)), key=means.__getitem__)}
    for mode in MODES[1:]:
        picks[mode] = lineup.best_simulated(means, result[mode])
    logged = lineup.best_simulated(means, result[log.get("risk_metric", "worst")])
    assert names(req["ours"][logged]) == submitted(seat["action"]), (seat["key"], logged)
    assert abs(means[logged] - log["mean_value"]) < 1e-10, seat["key"]
    assert abs(result["worst"][logged] - log["worst_value"]) < 1e-10, seat["key"]
    return {"picks": picks, "logged": logged, "rollouts": result["rollouts"],
            "selected_teams": {m: names(req["ours"][i]) for m, i in picks.items()}}


def holdout(seat, selection, peer, number, trials):
    req = seat["req"]
    # Only after ranking do we read the other player's choice. Reconstruct its
    # exact leads and reserves even if it never appeared in our predicted openings.
    actual_names = submitted(peer["action"])
    cards = {dex.to_id(mon["set"]["species"]): mon for team in peer["req"]["ours"] for mon in team}
    actual = [cards[name] for name in actual_names]
    picks = selection["picks"]
    result = simulate({"stage": "validate", "teams": {i: req["ours"][i] for i in set(picks.values())},
                       "opponents": req["theirs"], "actual": actual, "depth": req["depth"],
                       "seat": number, "trials": trials})
    predicted = [names(o["mons"]) for o in req["theirs"]]
    covered = any(set(t[:2]) == set(actual_names[:2]) and set(t) == set(actual_names) for t in predicted)
    return {**selection, "key": seat["key"], "actual_opening": actual_names, "actual_predicted": covered,
            "held_out_rollouts": result["rollouts"],
            "metrics": {m: result["results"][str(i)] for m, i in picks.items()}}


def changes(rows, mode, other):
    teams = [(r["selected_teams"][mode], r["selected_teams"][other]) for r in rows]
    return {"leads": sum(set(a[:2]) != set(b[:2]) for a, b in teams),
            "lead_order_only": sum(set(a[:2]) == set(b[:2]) and a[:2] != b[:2] for a, b in teams),
            "four": sum(set(a) != set(b) for a, b in teams),
            "either": sum(set(a[:2]) != set(b[:2]) or set(a) != set(b) for a, b in teams)}


def averages(rows, mode, block=None):
    metrics = [r["metrics"][mode] for r in rows]
    if block is not None:
        metrics = [m["blocks"][block] for m in metrics]
    return {k: mean(m[k] for m in metrics) for k in METRICS}


def paired_differences(rows, mode, reference):
    """Resample whole matches so the two player perspectives stay paired."""
    games = {}
    for row in rows:
        games.setdefault(row["key"].split("/")[0], []).append(row["metrics"])
    rng = Random(1729)
    n = len(games)
    draws = [rng.choices(range(n), k=n) for _ in range(10_000)]
    results = {}
    for metric in METRICS:
        deltas = [mean(m[mode][metric] - m[reference][metric] for m in pair) for pair in games.values()]
        bootstrap = sorted(sum(deltas[i] for i in indices) / n for indices in draws)
        results[metric] = {"delta": mean(deltas), "game_bootstrap_95": [bootstrap[249], bootstrap[9749]],
                           "games_up": sum(d > 0 for d in deltas), "games_down": sum(d < 0 for d in deltas)}
    return results


def build_report(rows, trials):
    comparisons = {}
    for mode, reference in (("worstOpening", "mean"), ("lowerQuarter", "mean"), ("lowerQuarter", "worstOpening")):
        comparisons[f"{mode}_vs_{reference}"] = {
            "changes": changes(rows, mode, reference), "held_out_differences": paired_differences(rows, mode, reference),
        }
    return {
        "trials_per_predicted_opening_per_block": trials, "trials_per_actual_opening_per_block": 2 * trials,
        "blocks": 4, "matches": len(rows) // 2, "archived_rollouts": sum(r["rollouts"] for r in rows),
        "mean_matches_logged": sum(r["picks"]["mean"] == r["logged"] for r in rows),
        "held_out_rollouts": sum(r["held_out_rollouts"] for r in rows),
        "actual_openings_predicted": sum(r["actual_predicted"] for r in rows),
        "held_out_scores": {m: averages(rows, m) for m in MODES},
        "held_out_blocks": [{m: averages(rows, m, b) for m in MODES} for b in range(4)],
        "comparisons": comparisons, "seats": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--trials", type=int, default=64, help="per predicted opening per block; actual gets twice this")
    parser.add_argument("--output", type=Path, help="write the per-seat scores and all four independent blocks as JSON")
    args = parser.parse_args()
    paired = []
    for d in (ROOT / "logs/pokemon").iterdir():
        paths = [d / f"player-{i}.jsonl" for i in (1, 2)]
        if all(p.is_file() for p in paths):
            paired.append((min(map(timestamp, paths)), d.name, paths))
    if not 0 < args.matches <= len(paired) or args.jobs < 1 or not 1 <= args.trials <= 128:
        parser.error("Invalid match, worker or seed count")
    seats = [{**preview(p), "key": f"{game}/{p.stem}"} for _, game, paths in sorted(paired)[-args.matches:] for p in paths]

    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        selected = list(workers.map(select, seats))
        print("Archived selections verified", len(seats), "rollouts", sum(r["rollouts"] for r in selected), flush=True)
        print("Changes versus mean", {m: changes(selected, m, "mean") for m in MODES}, flush=True)
        tasks = {workers.submit(holdout, s, selected[i], seats[i ^ 1], i, args.trials): i for i, s in enumerate(seats)}
        rows = [None] * len(seats)
        for task in as_completed(tasks):
            i = tasks[task]
            rows[i] = task.result()
            print("Validated", seats[i]["key"], rows[i]["held_out_rollouts"], flush=True)
    report = build_report(rows, args.trials)
    print("Changes: worst opening versus lower quarter", changes(rows, "lowerQuarter", "worstOpening"))
    for mode in MODES:
        print(mode, report["held_out_scores"][mode])
        for b, scores in enumerate(report["held_out_blocks"], 1):
            print("  block", b, scores[mode])
    print("Actual openings also predicted", report["actual_openings_predicted"], "/", len(rows))
    print("Held-out rollouts", report["held_out_rollouts"])
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
