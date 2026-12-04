"""Condition public Team Preview predictions on the opponent's revealed Pokémon."""

from collections import Counter, defaultdict
from itertools import combinations
from math import comb, isfinite

from . import dex


def drafted_forms(roster: list[dict], cards: list[dict], side: str) -> dict[str, str]:
    def family(species: str) -> str:
        return dex.to_id((dex.species(species) or {}).get("baseSpecies") or species)

    visible = Counter(family(entry.get("species", "")) for entry in roster)
    drafted = defaultdict(set)
    for card in cards:
        if card.get("_owner") == side and card.get("species"):
            drafted[family(card["species"])].add(card["species"])
    aliases = {}
    for base, names in drafted.items():
        if len(names) == 1 and visible[base] == 1:
            name = next(iter(names))
            if dex.to_id(name) != base:
                aliases[base] = name
    return aliases


def rank(known: set[str], available: set[str], required: set[str], leads: set[str],
         groups: list[dict], bring: int) -> list[tuple[tuple[str, ...], float]]:
    """At most three legal brought teams. Every weight is for the entire team, not each member."""
    missing = bring - len(known)
    if missing <= 0:
        return []
    unseen = sorted(available - known)
    pairs = combinations(unseen, min(missing, len(unseen)))
    # Smooth the four-Pokémon prior and the lead-pair likelihood separately. Actual leads are
    # certain members; a wrong prediction of their order of appearance doesn't rule out the four.
    uniform = 1 / comb(max(bring, len(known | available)), bring)
    lead_pairs = comb(bring, 2)
    masses = defaultdict(float)
    for group in groups:
        four = frozenset(map(dex.to_id, group.get("four", [])))
        weight = group.get("group_weight")
        if len(four) != bring or not isinstance(weight, (int, float)) or not isfinite(weight) or weight <= 0:
            continue
        if len(leads) == 2:
            matched = sum(group.get(f"{source}_weight", 0) for source in ("rule", "llm")
                          if {dex.to_id(s) for s in group.get(f"{source}_leads", [])} == leads)
            weight = 0.75 * matched + 0.25 * weight / lead_pairs
        masses[four] += weight
    background = uniform / lead_pairs if len(leads) == 2 else uniform
    weights = {p: 0.85 * masses[frozenset(known.union(p))] + 0.15 * background
               for p in pairs if required <= known.union(p)}
    if not weights:
        return []
    marginal = {s: sum(w for p, w in weights.items() if s in p) for s in unseen}
    # Keep the MAP team first. For the other seats value both retained team probability and
    # the marginal probability of a reserve not represented by an earlier team.
    chosen = [max(weights, key=weights.get)]
    covered = set(chosen[0])
    while len(chosen) < min(3, len(weights)):
        next_team = max((p for p in weights if p not in chosen),
                        key=lambda p: weights[p] + sum(marginal[s] for s in p if s not in covered) / missing)
        chosen.append(next_team)
        covered.update(next_team)
    kept = sum(weights[p] for p in chosen)
    return [(p, weights[p] / kept) for p in chosen]
