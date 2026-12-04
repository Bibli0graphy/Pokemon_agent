"""Compare archived single-roster searches with public, seat-local bench hypotheses."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.pokemon import dex, pool, simsearch, turn_llm


def records(file):
    with file.open() as source:
        yield from map(json.loads, source)


def ordinary(row):
    return (row.get("event") == "decision" and row.get("phase") == "moving"
            and not any(row["observation"]["force_switch"]))


def slot_key(action):
    kind = action["type"]
    if kind == "move":
        return kind, dex.to_id(action["move_id"]), action.get("target") or 0
    if kind == "switch":
        return kind, dex.to_id(action["species"])
    return (kind,)


def coverage(result, actual, actual_team, cap):
    scenarios = result["opponentScenarios"]
    switched = {i: s for i, s in enumerate(actual) if s[0] == "switch"}
    mass = Counter()
    exact_on_actual_team = False
    assert math.isclose(sum(s["weight"] for s in scenarios), 1)
    for s in scenarios:
        assert len(s["team"]) == len(set(s["team"])) <= 4
        assert s["weight"] > 0 and len(s["replies"]) <= cap
        assert math.isclose(sum(r["w"] for r in s["replies"]), 1)
        for reply in s["replies"]:
            pair = tuple(map(slot_key, reply["slots"]))
            assert all(slot[1] in s["team"] for slot in pair if slot[0] == "switch")
            mass[pair] += s["weight"] * reply["w"]
            if pair == actual and set(s["team"]) == actual_team:
                exact_on_actual_team = True
    assert math.isclose(sum(mass.values()), 1)
    team_weight = sum(s["weight"] for s in scenarios if all(a[1] in s["team"] for a in switched.values()))
    chosen = result["ranked"][0] if result["ranked"] else {"samples": 0}
    return {"team": team_weight > 0,
            "switch_slot": any(all(pair[i] == a for i, a in switched.items()) for pair in mass),
            "exact": actual in mass, "top16": actual in dict(mass.most_common(cap)), "size": len(mass),
            "actual_four": any(set(s["team"]) == actual_team for s in scenarios), "exact_on_actual_four": exact_on_actual_team,
            "worlds": len(scenarios), "team_weight": team_weight, "least_samples": min(s["rollouts"] for s in scenarios),
            "chosen_samples": min(chosen.get("samplesByBench", [chosen["samples"]]))}


def replay_seat(task):
    directory, seat, live = task
    peer = {}
    actual_team = set()
    for row in records(directory / f"player-{3-seat}.jsonl"):
        if ordinary(row):
            peer[row["turn"]] = row["action"]
        elif row.get("event") == "decision" and row.get("phase") == "team_preview":
            actual_team = {dex.to_id(s) for s in row["action"]["bring"]}
    assert len(actual_team) == 4
    preview, groups, out = {}, [], []
    history = turn_llm.TurnFallback()
    with TemporaryDirectory() as scratch, closing(simsearch.Engine()) as engine:
        cards = pool.MatchCards(Path(scratch) / "cards.sqlite")
        for row in records(directory / f"player-{seat}.jsonl"):
            if row.get("event") == "action_result":
                post = (row["response"].get("state") or {}).get("observation") or {}
                history.observe(post)
                if post.keys() & {"available_cards", "rosters", "picks"}:
                    cards.observe(post, row.get("agent_id"))
                continue
            if row.get("event") != "decision":
                continue
            obs = row["observation"]
            cards.observe(obs, row.get("agent_id"))
            history.observe(obs)
            if row["phase"] == "team_preview":
                preview = obs
                groups = row["evaluation"].get("lineup_llm", {}).get("groups", [])
            if not ordinary(row):
                continue
            turn = row["turn"]
            call = next(c for c in reversed(row["simulator_calls"])
                        if c["input"]["cmd"] == "search" and c["status"] == "completed")
            req = call["input"]
            commands = call.get("review_commands", [])
            state = next((c["state"] for c in reversed(commands) if c["cmd"] == "rebuild"), req["state"])
            old = {k: v for k, v in state.items() if k != "opponentBenches"}
            confirmed = [m for m in old["sides"][1]["mons"] if m.get("rosterSource") != "preview_guess"]
            current = simsearch.build_state({**obs, "protocol_log": history.history.get("protocol_log", [])},
                                            cards.cards(), preview=preview, opening_groups=groups)
            assert current, (directory.name, seat, turn)
            foes = current["sides"][1]["mons"]
            assert [m["key"] for m in foes if m.get("rosterSource") != "preview_guess"] == [m["key"] for m in confirmed]
            # Vary only the hypothesized bench. Public HP, history, root options and any
            # corrections approved by the archived review stay identical in the paired replay.
            reserves = [m for m in foes if m.get("rosterSource") == "preview_guess"]
            new = dict(old)
            new["sides"] = [old["sides"][0], {**old["sides"][1], "mons": confirmed + reserves}]
            if current.get("opponentBenches"):
                new["opponentBenches"] = current["opponentBenches"]
            ms = min([req["budget_ms"]] + [c["budget_ms"] for c in commands if c["cmd"] == "run"]) if live else -1
            options = req.get("opts", {})
            baseline = engine.search(old, ms, options)
            results = [baseline, baseline if new == old else engine.search(new, ms, options)]
            for result in results:
                assert result and not result["failed"], (directory.name, seat, turn, engine.last_error)
                if live:
                    assert result["ranked"] and all(s["rollouts"] for s in result["opponentScenarios"])
                    assert all(n > 0 for n in result["ranked"][0].get("samplesByBench", []))
            # The other seat's command is first consulted after both candidate lists are finalized.
            actual = tuple(slot_key(peer[turn][f"slot_{i}"]) for i in (0, 1))
            before, after = [coverage(r, actual, actual_team, options.get("maxTheirs", 16)) for r in results]
            out.append({"match": directory.name[:8], "seat": seat, "turn": turn, "actual": actual,
                        "switch": any(s[0] == "switch" for s in actual), "before": before, "after": after})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--live", action="store_true", help="use each seat's recorded search budget and run real rollouts")
    args = parser.parse_args()
    paired = [(min(next(records(f))["timestamp_utc"] for f in (d / "player-1.jsonl", d / "player-2.jsonl")), d)
              for d in (ROOT / "logs/pokemon").iterdir() if all((d / f"player-{i}.jsonl").is_file() for i in (1, 2))]
    if not 0 < args.matches <= len(paired) or args.jobs < 1:
        parser.error("Expected a positive worker count and enough paired matches")
    games = [d for _, d in sorted(paired)[-args.matches:]]
    with ThreadPoolExecutor(max_workers=args.jobs) as workers:
        rows = [r for seat in workers.map(replay_seat, [(d, s, args.live) for d in games for s in (1, 2)]) for r in seat]
    switched = [r for r in rows if r["switch"]]
    missed = [r for r in switched if not r["before"]["team"]]
    stays = [r for r in rows if not r["switch"]]
    print("matches", " ".join(d.name[:8] for d in games), "switches", len(switched), "stays", len(stays))
    for version in ("before", "after"):
        totals = {key: sum(r[version][key] for r in switched) for key in ("team", "switch_slot", "exact", "top16")}
        print(version, json.dumps({"switches": totals, "stays": sum(r[version]["exact"] for r in stays),
              "stays_top16": sum(r[version]["top16"] for r in stays), "world_counts": Counter(r[version]["worlds"] for r in rows),
              "missed_actual_four": sum(r[version]["actual_four"] for r in missed),
              "missed_exact_on_actual_four": sum(r[version]["exact_on_actual_four"] for r in missed),
              "max_distinct": max(r[version]["size"] for r in rows), "least_samples": min(r[version]["least_samples"] for r in rows),
              "least_chosen_samples": min(r[version]["chosen_samples"] for r in rows)}))
    for label, subset in (("switches", switched), ("stays", stays)):
        print(label, "gained", sum(not r["before"]["exact"] and r["after"]["exact"] for r in subset),
              "lost", sum(r["before"]["exact"] and not r["after"]["exact"] for r in subset))
    print("previously absent", len(missed))
    for r in missed:
        print(r["match"], r["seat"], r["turn"], next(s[1] for s in r["actual"] if s[0] == "switch"),
              *(int(r["after"][k]) for k in ("team", "switch_slot", "exact")), round(r["after"]["team_weight"], 3))


if __name__ == "__main__":
    main()
