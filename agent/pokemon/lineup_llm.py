"""Predict a second opposing lead pair for each rule-selected Team Preview group."""

from __future__ import annotations

import json
import os
from time import monotonic

from . import dex, llm_client, observation, simsearch
from .battle import card_for_summary
from .bench import drafted_forms

MAX_WAIT_SECONDS = 50.0
RULE_SHARE = 0.7
LLM_SHARE = 0.3
# A and B are the rule leads. An unordered pair has exactly five alternatives.
ALTERNATIVES = {"AC": (0, 2), "AD": (0, 3), "BC": (1, 2), "BD": (1, 3), "CD": (2, 3)}
INSTRUCTIONS = (
    "Predict rival openings in a Gen 9 VGC doubles draft. You see both public team sheets. "
    "For each group, assume the rival has already chosen precisely those four Pokemon. "
    "A+B are their rule-predicted leads. Pick the most plausible distinct lead pair against our six, "
    "from the rival's perspective. Consider speed control, disruption, offensive synergy, abilities, "
    "partner immunities, and which Pokemon work better in reserve. The rival may be human or another "
    "agent. Return one of AC, AD, BC, BD, CD for each group. Use only the listed sets."
)


def request_with_drafted_forms(
    ours: list[list[dict]], theirs: list[tuple[list[dict], float]], obs: dict, cards: list[dict]
) -> tuple[dict | None, dict]:
    """Resolve a masked preview slot only from a uniquely identified, publicly drafted card."""
    def resolve(team: list[dict], aliases: dict[str, str]) -> list[dict]:
        return [{**mon, "species": aliases.get(dex.to_id(mon.get("species")), mon.get("species"))} for mon in team]

    our_roster = observation.your_roster(obs)
    their_roster = observation.opponent_roster(obs)
    our_forms = drafted_forms(our_roster, cards, "ours")
    their_forms = drafted_forms(their_roster, cards, "theirs")
    if not (our_forms or their_forms):
        return None, obs
    request = simsearch.lineup_request(
        [resolve(team, our_forms) for team in ours],
        [(resolve(team, their_forms), weight) for team, weight in theirs], cards,
    )
    return request, {
        **obs, "your_roster": resolve(our_roster, our_forms), "opponent_roster": resolve(their_roster, their_forms),
    }


def _sheet(roster: list[dict], cards: list[dict], side: str) -> list[dict]:
    sheet = []
    for entry in roster:
        card = card_for_summary(entry, cards, side)
        if card is not None:
            sheet.append({
                "species": card.species, "types": card.types, "ability": card.ability,
                "item": card.item, "moves": card.moves, "stats": card.stats,
            })
    return sheet


class LeadPredictor:
    """One seat owns its last prediction so rereading the same preview does not bill twice."""

    def __init__(self) -> None:
        self.enabled = os.getenv("POKEMON_LINEUP_LLM_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
        self.model, self.effort = llm_client.configured_model()
        self._last_input: str | None = None
        self._last_reply: tuple[str, dict] = ("", {})

    def _predict(self, groups: dict, obs: dict, cards: list[dict], deadline: float, report: dict) -> tuple[str, dict]:
        if not self.enabled:
            return "disabled", {}
        key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not key or key == "sk-...":
            return "missing_key", {}
        prompt = json.dumps({
            "our_six": _sheet(observation.your_roster(obs), cards, "ours"),
            "rival_six": _sheet(observation.opponent_roster(obs), cards, "theirs"),
            "rival_groups": groups,
        }, separators=(",", ":"))
        started = monotonic()
        report["cached"] = prompt == self._last_input
        if not report["cached"]:
            timeout = min(MAX_WAIT_SECONDS, deadline - started)
            if timeout < 2.0:
                return "insufficient_time", {}
            pair_schema = {"type": "string", "enum": list(ALTERNATIVES)}
            body = llm_client.response_body(
                self.model, self.effort, INSTRUCTIONS, prompt, "opponent_leads",
                {name: pair_schema for name in groups},
            )
            self._last_reply = llm_client.request_json(body, key, timeout)
            self._last_input = prompt
        report["wait_ms"] = round((monotonic() - started) * 1000)
        return self._last_reply

    def expand(self, opponents: list[dict], obs: dict, cards: list[dict], deadline: float) -> tuple[list[dict], dict]:
        groups = {
            f"G{i}": {slot: mon["set"]["species"] for slot, mon in zip("ABCD", entry["mons"], strict=True)}
            for i, entry in enumerate(opponents, 1)
        }
        report = {"model": self.model, "reasoning_effort": self.effort}
        status, choices = self._predict(groups, obs, cards, deadline, report)

        expanded, details = [], []
        for (name, slots), opponent in zip(groups.items(), opponents, strict=True):
            mons, weight = opponent["mons"], opponent["w"]
            choice = choices.get(name)
            pair = ALTERNATIVES.get(choice) if isinstance(choice, str) else None
            row = {
                "group": name, "four": list(slots.values()), "group_weight": weight,
                "rule_leads": [slots["A"], slots["B"]], "rule_weight": weight,
                "llm_leads": [], "llm_weight": 0.0,
            }
            if pair is None:
                expanded.append(opponent)
            else:
                alternate = [mons[i] for i in pair] + [mon for i, mon in enumerate(mons) if i not in pair]
                expanded.append({**opponent, "w": weight * RULE_SHARE})
                expanded.append({**opponent, "mons": alternate, "w": weight * LLM_SHARE})
                row.update(rule_weight=weight * RULE_SHARE, llm_weight=weight * LLM_SHARE,
                           llm_leads=[mon["set"]["species"] for mon in alternate[:2]])
            details.append(row)
        count = len(expanded) - len(opponents)
        if status == "completed":
            status = "used" if count == len(opponents) else "partial"
            if not count:
                status = "invalid_response"
        report.update(status=status, alternatives=count, openings=len(expanded), groups=details)
        return expanded if count else opponents, report
