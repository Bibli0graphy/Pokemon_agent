"""Compare draft denial rules on each seat's recorded pre-pick state."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.pokemon import dex, draft, learn
from agent.pokemon.pool import MatchCards
from altruagent.models import LegalAction


def first_timestamp(path):
    with path.open() as source:
        return json.loads(next(source))["timestamp_utc"]


def replay_pick(row, cards):
    obs, owner = row["observation"], row["agent_id"]
    legal = [LegalAction(action_id, None, {}) for action_id in row["legal_actions"]]
    selected = draft.choose_from_actions(obs, agent_id=owner, legal_actions=legal, pool_cards=cards)
    sets = {card["card_id"]: card for card in cards}
    rosters = {seat: [{**sets[entry["card_id"]], **entry} for entry in roster]
               for seat, roster in obs["rosters"].items()}
    ours = rosters[owner]
    (theirs,) = [roster for seat, roster in rosters.items() if seat != owner]
    number = obs["pick_number"]
    full = len(theirs) >= 6
    # The original picker applied this snake weight even after the final pick.
    next_owner = draft.pick_owner(number + 1, we_are_first=owner == obs["first_drafter"])
    old_weight = 0.8 if next_owner == "them" else 0.4
    new_weight = draft.denial_weight(obs, owner)
    unknown_items = {"", "unknown", "unknownitem", "none", "noitem"}
    rival_items = {dex.to_id(member["item"]) for member in theirs} - unknown_items
    scores = {mode: {} for mode in ("old", "full_only", "item_only", "both")}
    conflicts = 0
    for action in legal:
        card_id = action.action_id.removeprefix("draft_pick:")
        card = sets[card_id]
        ours_gain = draft.marginal_value(card, ours)
        old_score = ours_gain + old_weight * draft.marginal_value(card, theirs)
        collision = dex.to_id(card["item"]) in rival_items
        conflicts += collision
        scores["old"][card_id] = old_score
        scores["full_only"][card_id] = ours_gain if full else old_score
        scores["item_only"][card_id] = ours_gain if collision else old_score
        expected = ours_gain if full or collision else old_score
        scores["both"][card_id] = expected
        actual = draft.score_card(card, our_roster=ours, their_roster=theirs, denial=new_weight)
        if actual != expected:
            raise AssertionError((owner, number, card_id, expected, actual))
    winners = {mode: min(table, key=lambda key: (-table[key], key)) for mode, table in scores.items()}
    if selected is None or selected.action_id != "draft_pick:" + winners["both"]:
        raise AssertionError((owner, number, selected, winners))
    return {**winners, "number": number, "full": full, "conflicts": conflicts, "legal": len(legal),
            "logged": row["action"]["action_id"].removeprefix("draft_pick:")}


def replay_seat(path, cache):
    cards = MatchCards(cache)
    picks = []
    with path.open() as source:
        for row in map(json.loads, source):
            if row["event"] == "action_result":
                post = (row["response"].get("state") or {}).get("observation") or {}
                if post.keys() & {"rosters", "picks", "available_cards"}:
                    cards.observe(post, row.get("agent_id"))
            elif row["event"] == "decision":
                if row["phase"] != "draft":
                    break
                obs = row["observation"]
                learn.from_observation(obs)
                cards.observe(obs, row["agent_id"])
                picks.append(replay_pick(row, cards.cards()))
    if len(picks) != 6:
        raise ValueError(f"Expected six draft decisions in {path}, found {len(picks)}")
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=int, default=10)
    args = parser.parse_args()
    paired = []
    for directory in (ROOT / "logs/pokemon").iterdir():
        paths = [directory / f"player-{seat}.jsonl" for seat in (1, 2)]
        if all(path.is_file() for path in paths):
            paired.append((min(map(first_timestamp, paths)), directory, paths))
    if not 0 < args.matches <= len(paired):
        parser.error("Expected a positive match count and enough paired logs")
    picks = []
    with TemporaryDirectory() as scratch:
        for _, directory, paths in sorted(paired)[-args.matches:]:
            game = []
            for seat, path in enumerate(paths, 1):
                cache = Path(scratch) / f"{directory.name}-{seat}.sqlite"
                for pick in replay_seat(path, cache):
                    game.append({**pick, "match": directory.name, "seat": seat})
            game.sort(key=lambda p: p["number"])
            if [p["number"] for p in game] != list(range(1, 13)):
                raise ValueError(f"Incomplete draft in {directory}")
            picks.extend(game)

    print("Matches:", " ".join(dict.fromkeys(p["match"][:8] for p in picks)))
    print("Old picks matching log:", sum(p["old"] == p["logged"] for p in picks), "/", len(picks))
    print("Verified candidate scores:", sum(p["legal"] for p in picks))
    print("Changed picks by rule (full only / item only / both):")
    for label, group in (
        ("Opponent full", [p for p in picks if p["full"]]),
        ("Slot open, conflicting item offered", [p for p in picks if not p["full"] and p["conflicts"]]),
        ("Slot open, no conflicting item offered", [p for p in picks if not p["full"] and not p["conflicts"]]),
        ("All decisions", picks),
    ):
        counts = [sum(p[mode] != p["old"] for p in group) for mode in ("full_only", "item_only", "both")]
        print(f"  {label} ({len(group)} picks):", *counts)
    print("Changed picks (match / player / overall pick / old / new):")
    for p in picks:
        if p["both"] != p["old"]:
            print(p["match"][:8], p["seat"], p["number"], p["old"], p["both"])


if __name__ == "__main__":
    main()
