"""Search the battle on the real Showdown rules engine instead of scoring it with heuristics.

``pokemon/battle.py`` ranks a turn by hand-written scores, so every rule it was never taught (a Choice
lock, Focus Sash against Fake Out, Trick Room against Tailwind) is a blind spot that only a lost game
reveals. Here the rules come from ``@pkmn/sim`` itself, the engine Showdown runs on: the live battle is
rebuilt from the observation, each of our joint choices is played against the foe's likely replies for a
few turns, and the plan that wins most often is returned (``pokemon/sim/engine.js``).

Open team sheets supply the available sets. Until all four opponents are revealed, the search
evaluates the same actions against weighted teams consistent with the seat's public observations.

Everything here is optional. No Node, no ``npm install``, a timeout or an unreadable board all return
``None`` and the caller can choose another policy for the current decision.
"""

from __future__ import annotations

import atexit
import json
import os
import select
import shutil
import subprocess
import threading
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import actions, bench, dex, observation
from .battle_history import BattleHistory, revealed_identities, team_key

SIM_DIR = Path(__file__).resolve().with_name("sim")
SIM_PACKAGE = SIM_DIR.parents[2] / "node_modules" / "@pkmn" / "sim" / "package.json"
ENGINE_GRACE_SECONDS = 2.0
REDIRECTION = {"followme", "ragepowder", "spotlight"}
# Such a turn no longer proves that a queued move observed after Encore had lower priority.
QUEUE_REORDERING_MOVES = {"afteryou", "quash", "instruct", "round", "pursuit", "shelltrap",
                         "firepledge", "grasspledge", "waterpledge"}
PROTECT_LIKE = {
    "protect",
    "detect",
    "spikyshield",
    "kingsshield",
    "banefulbunker",
    "silktrap",
    "obstruct",
    "burningbulwark",
    "endure",
    "maxguard",
}
CHOICE_ITEMS = {"choiceband", "choicespecs", "choicescarf"}
WEATHERS = {"raindance", "sunnyday", "sandstorm", "snowscape", "hail"}
WEATHER_BALL_TYPES = {"raindance": "Water", "sunnyday": "Fire", "sandstorm": "Rock",
                      "snowscape": "Ice", "hail": "Ice"}
NORMAL_TYPE_ABILITIES = {"aerilate": "Flying", "galvanize": "Electric", "pixilate": "Fairy",
                         "refrigerate": "Ice", "dragonize": "Dragon"}
OWN_TYPE_MOVES = {"judgment", "multiattack", "naturalgift", "revelationdance", "technoblast",
                  "terrainpulse", "weatherball"}
TERRAINS = {"electricterrain", "grassyterrain", "mistyterrain", "psychicterrain"}
SCREENS = {"reflect", "lightscreen", "auroraveil"}
SIDE_TIMERS = SCREENS | {"tailwind"}
DURATION_ITEMS = {
    **dict.fromkeys(SCREENS, "lightclay"),
    **dict.fromkeys(TERRAINS, "terrainextender"),
    "raindance": "damprock", "sunnyday": "heatrock", "sandstorm": "smoothrock",
    "snowscape": "icyrock", "hail": "icyrock",
}
BRING = 4
PARADOX_ABILITIES = ("protosynthesis", "quarkdrive")
STATS = ("atk", "def", "spa", "spd", "spe")
GENDER_CODES = {"M": "M", "MALE": "M", "F": "F", "FEMALE": "F", "N": "N", "NEUTRAL": "N", "GENDERLESS": "N"}
ReviewBattle = Callable[[dict, dict, bool], dict | None]


def available() -> bool:
    """Check the Node dependency installed in the starter project's root."""
    if os.environ.get("POKEMON_SIM", "1") == "0":
        return False
    return bool(shutil.which("node")) and SIM_PACKAGE.is_file()


class Engine:
    """One Node process per seat. A failed request can start a fresh process on the next decision."""

    def __init__(self, *, record_call: Callable[[dict], None] | None = None) -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._next_id = 0
        self._record_call = record_call
        self.last_error: str | None = None

    @property
    def usable(self) -> bool:
        return available()

    def _start(self) -> None:
        self._proc = subprocess.Popen(
            ["node", str(SIM_DIR / "server.js")],
            cwd=str(SIM_DIR),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        atexit.register(self.close)

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            atexit.unregister(self.close)
            try:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            finally:
                if proc.stdin:
                    proc.stdin.close()
                if proc.stdout:
                    proc.stdout.close()

    def search(self, state: dict, budget_ms: int, opts: dict | None = None, *,
               review: ReviewBattle | None = None, deadline: float | None = None) -> dict | None:
        """The engine's ranked plans for ``state`` within ``budget_ms`` (plus a safety margin), or ``None``."""
        return self._call({"cmd": "search", "state": state, "budget_ms": budget_ms, "opts": opts or {}},
                          budget_ms, review=review, hard_deadline=deadline)

    def lineups(self, req: dict, budget_ms: int) -> dict | None:
        """Values of each candidate Team Preview lineup of ours against the foe's likely lineups, or ``None``."""
        return self._call({"cmd": "lineups", "req": {**req, "ms": budget_ms}}, budget_ms)

    def _call(self, payload: dict, budget_ms: int, *, review: ReviewBattle | None = None,
              hard_deadline: float | None = None) -> dict | None:
        if not self.usable:
            return None
        with self._lock:
            self._next_id += 1
            request = {"id": self._next_id, **payload}
            if self._record_call is not None and payload["cmd"] == "search":
                request["capture_battle"] = True
            if review:
                request["review_battle"] = True
            trace = None
            try:
                wire = json.dumps(request, separators=(",", ":")).encode() + b"\n"
                if self._record_call is not None:
                    # Keep the exact wire payload independent of subsequent changes to the caller's dict.
                    trace = {"input": json.loads(wire), "battle": None, "status": "not_sent"}
                    self._record_call(trace)
                if self._proc is None or self._proc.poll() is not None:
                    self._start()
                assert self._proc is not None and self._proc.stdin and self._proc.stdout
                self._proc.stdin.write(wire)
                self._proc.stdin.flush()
                if trace is not None:
                    trace["status"] = "sent"
                limit = hard_deadline if hard_deadline is not None else float("inf")
                deadline = min(limit, time.monotonic() + budget_ms / 1000.0 + ENGINE_GRACE_SECONDS)
                pending = bytearray()
                board = payload.get("state")
                rebuilt = approved = False
                while True:
                    reply = self._read_reply(self._proc.stdout.fileno(), pending, deadline)
                    if reply.get("id") != request["id"]:
                        continue
                    if reply.get("event") == "battle_loaded":
                        if trace is not None:
                            trace["battle"] = reply.get("battle")
                            if reply.get("error"):
                                trace["snapshot_error"] = reply["error"]
                        if review:
                            if approved or not reply.get("battle"):
                                raise ValueError("Missing or unexpected review snapshot")
                            corrected = review(board, reply["battle"], rebuilt)
                            if corrected is not None:
                                if rebuilt:
                                    raise ValueError("Correction could not be verified")
                                board, rebuilt = corrected, True
                                command = {"id": request["id"], "cmd": "rebuild", "state": board}
                                if trace is not None:
                                    trace["initial_battle"] = reply["battle"]
                            else:
                                left = limit - time.monotonic() - ENGINE_GRACE_SECONDS
                                ms = int(min(budget_ms, left * 1000))
                                if ms <= 0:
                                    raise TimeoutError("No search time left after review")
                                command = {"id": request["id"], "cmd": "run", "budget_ms": ms}
                                approved = True
                            wire = json.dumps(command, separators=(",", ":")).encode() + b"\n"
                            self._proc.stdin.write(wire)
                            self._proc.stdin.flush()
                            if trace is not None:
                                trace.setdefault("review_commands", []).append(json.loads(wire))
                            deadline = min(limit, time.monotonic() + ENGINE_GRACE_SECONDS
                                           + command.get("budget_ms", 0) / 1000)
                        continue
                    if reply.get("error"):
                        raise RuntimeError(reply["error"])
                    if review and not approved:
                        raise ValueError("Search returned without review approval")
                    if trace is not None:
                        trace["status"] = "completed"
                    return reply.get("result")
            except Exception as exc:  # noqa: BLE001 - a broken engine must never cost a match
                self.last_error = str(exc)[:600]
                if trace is not None:
                    if trace["status"] == "sent":
                        trace["status"] = "timeout" if isinstance(exc, TimeoutError) else "error"
                    trace["error"] = self.last_error
                self.close()
                return None

    @staticmethod
    def _read_reply(fd: int, pending: bytearray, deadline: float) -> dict:
        # A root snapshot may span pipe reads, or share a read with the final result.
        while True:
            end = pending.find(b"\n")
            if end >= 0:
                line = pending[:end]
                del pending[:end + 1]
                return json.loads(line)
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise TimeoutError("search timed out")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("engine closed")
            pending.extend(chunk)


# -- the live state --------------------------------------------------------------------------


def _norm(name: Any) -> str:
    return dex.to_id(name)


def _is_fainted(mon: dict) -> bool:
    hp = mon.get("current_hp")
    if hp is None:
        hp = mon.get("current_hp_fraction")
    return bool(mon.get("fainted")) or (hp or 0) <= 0


def observed_hp(mon: dict, *, ours: bool) -> dict:
    """Keep the seat's exact HP and the opponent's public /100 reading distinct."""
    hp, maximum = mon.get("current_hp"), mon.get("max_hp")
    if type(hp) is int and type(maximum) is int and maximum > 0 and 0 <= hp <= maximum:
        if ours:
            return {"hpFrac": hp / maximum, "fainted": hp == 0, "observedHP": {"hp": hp, "max": maximum}}
        if maximum == 100:
            return {"hpFrac": hp / 100, "fainted": hp == 0}
    fraction = mon.get("current_hp_fraction")
    if mon.get("fainted"):
        return {"hpFrac": 0.0, "fainted": True}
    if type(fraction) in (int, float) and 0 <= fraction <= 1:
        if not ours:
            fraction = int(fraction * 100 + 0.5) / 100
        return {"hpFrac": float(fraction), "fainted": fraction == 0}
    return {}


def _card_for(species: Any, cards: list[dict]) -> dict | None:
    want = _norm(species)
    bare = None
    for card in cards or []:
        if _norm(card.get("species")) == want:
            if card.get("moves"):
                return card
            bare = bare or card
    if bare is None and "*" in str(species):
        # Showdown's wildcard forme ("Urshifu-*"): the team sheet shows which one, the preview does not
        for card in cards or []:
            if card.get("moves") and _norm(card.get("species")).startswith(want):
                return card
    return bare if bare is not None and bare.get("moves") else None


def gender_code(value: Any) -> str | None:
    """Showdown accepts N for genderless. Missing or unknown data must stay unset."""
    return GENDER_CODES.get(value.strip().upper()) if isinstance(value, str) else None


def _roster_genders(roster: list) -> dict[str, str]:
    return {_norm(mon.get("species")): code for mon in roster if mon and (code := gender_code(mon.get("gender")))}


def _gender_keys(species: str) -> tuple[str, str]:
    # A masked Team Preview forme (e.g. Urshifu-*) identifies the family under Species Clause.
    family = (dex.species(species) or {}).get("baseSpecies") or species
    return _norm(species), _norm(family) + "*"


def _protocol_gender(parts: list[str]) -> tuple[str, str, str] | None:
    if len(parts) < 4 or parts[1] not in ("poke", "switch", "drag", "replace", "detailschange"):
        return None
    position = parts[2].partition(":")[0]
    valid = ("p1", "p2") if parts[1] == "poke" else ("p1a", "p1b", "p2a", "p2b")
    if position not in valid:
        return None
    # Details identify the species even if its on-field nickname is different.
    name, *details = (part.strip() for part in parts[3].split(","))
    gender = next((part for part in details if part in ("M", "F", "N")), None)
    if not name or gender is None:
        return None
    species = _norm(name) + ("*" if name.endswith("-*") else "")
    return position[:2], species, gender


def _set_of(card: dict, owner: str | None = None, gender: Any = None) -> dict:
    spec = {
        "species": card.get("species"),
        "item": card.get("item") or "",
        "ability": card.get("ability") or "",
        "moves": list(card.get("moves") or []),
        "nature": card.get("nature") or "Hardy",
        "evs": dict(card.get("evs") or {}),
        "ivs": dict(card.get("ivs") or {}),
        "level": int(card.get("level") or 50),
        "teraType": card.get("tera_type") or None,
    }
    on_this_side = card.get("_owner") in (None, owner)
    known = (dex.species(spec["species"]) or {}).get("gender") or gender_code(gender)
    if not known and on_this_side:
        known = gender_code(card.get("gender"))
    if known:
        spec["gender"] = known
    return spec


def _tera_type(value: dict) -> str | None:
    """The Tera type the observation says this Pokémon has, or ``None``.

    A terastallized Pokémon's ``types`` list collapses to the Tera type alone;
    the engine otherwise defaults to the species' first type, which is what an
    un-terastallized board should stay on."""
    if not value.get("is_terastallized"):
        return None
    types = [t for t in (value.get("types") or []) if isinstance(t, str)]
    if len(types) == 1:
        return str(types[0]).title()
    return None


def _effect_id(name: str) -> str:
    effect = _norm(name.removeprefix("move:"))
    return "snowscape" if effect == "snow" else effect


@dataclass(frozen=True)
class _EffectStart:
    completed_turns: int
    item: str | None = None
    persistent: bool = False
    estimated_start: bool = False
    source_ident: str | None = None
    layers: int = 0

    def remaining(self, effect: str, completed: int, observed_active: bool) -> int:
        elapsed = max(0, completed - self.completed_turns)
        turns = 4 if effect == "tailwind" else 5
        if self.persistent and effect in ("tailwind", "trickroom"):
            turns += 2
        extender = DURATION_ITEMS.get(effect)
        if extender and (self.item == extender or (self.item is None and observed_active and elapsed >= turns)):
            # With a missing setter, continued presence past turn five reveals the extender.
            turns = 8
        return max(0, turns - elapsed)


@dataclass
class _MoveEffect:
    ends_after: int | None = None
    move: str | None = None
    counter: int = 0
    override_pending: bool = False

    def active_at(self, completed: int) -> bool:
        return self.ends_after is None or self.ends_after > completed


class LogFacts:
    """Public move history, restrictions, held items and effects needed to restore a battle."""

    def __init__(self, initial_items: dict[str, str] | None = None,
                 initial_abilities: dict[str, str] | None = None) -> None:
        self.history = BattleHistory()
        self.turn = 0
        self.upkeep_turn: int | None = None
        self.moves: dict[str, int] = {}
        self.last_move: dict[str, tuple[str, int]] = {}
        self.entered: dict[str, int] = {}
        self.active_turns: dict[str, int] = {}
        self.pp_used: dict[str, dict[str, int]] = {}
        self.choice_locks: dict[str, str] = {}
        self.move_effects: dict[str, dict[str, _MoveEffect]] = {}
        self.acted: set[str] = set()
        self.regular_queue = False
        self.instructed: str | None = None
        self.last_actor: str | None = None
        self.last_ident: str | None = None
        self.paradox_boosts: dict[str, dict] = {}
        self.fallen: dict[str, int] = {}
        self.held_items = dict(initial_items or {})
        self.base_abilities = initial_abilities or {}
        self.abilities = dict(self.base_abilities)
        self.types: dict[str, tuple[str, ...]] = {}
        self.tera_types: dict[str, str] = {}
        self.active_slots: dict[str, str] = {}
        # Empty slots still have an identifiable last occupant in Showdown's replacement request.
        self.last_occupants: dict[str, str | None] = {}
        self.observed_volatiles: dict[str, set[str]] = {}
        self.magic_room = False
        self.sleep: dict[str, dict[str, int]] = {}
        self.flinched: set[str] = set()
        self._flinch_hit: tuple[str, str, dict] | None = None
        self.field_timers: dict[str, _EffectStart] = {}
        self.side_starts: dict[str, dict[str, _EffectStart]] = {"p1": {}, "p2": {}}
        self.roster: dict[str, list[str]] = {"p1": [], "p2": []}
        self.saw_start = False
        self.opening_slots: dict[str, str] = {}
        self.genders: dict[tuple[str, str], str] = {}
        self.wishes: dict[str, tuple[str, int]] = {}  # field position -> (caster's team key, cast turn)
        self._new_wish_actor: str | None = None

    @staticmethod
    def _key(ident: str) -> str:
        return team_key(ident)

    def position_keys(self, team: dict, active: list) -> list[str | None]:
        """Resolve both field positions before inferring either empty slot from the team flags."""
        roster = {key: mon for key, mon in team.items() if isinstance(mon, dict)}
        by_species = {_norm(mon.get("species")): key for key, mon in roster.items()}
        prefix = next(iter(roster), "")[:2]
        keys: list[str | None] = []
        unresolved = []
        for index, letter in enumerate("ab"):
            seen = active[index] if index < len(active) else None
            if seen:
                keys.append(by_species.get(_norm(seen.get("species"))))
            else:
                key = self.last_occupants.get(prefix + letter)
                if key in roster and _is_fainted(roster[key]):
                    keys.append(key)
                else:
                    keys.append(None)
                    unresolved.append(index)
        # A partial protocol can omit a faint. Only a unique remaining body identifies the slot.
        if len(unresolved) == 1:
            remaining = [k for k, m in roster.items() if k not in keys and _is_fainted(m)]
            candidates = [k for k in remaining if roster[k].get("active")] or remaining
            if len(candidates) == 1:
                keys[unresolved[0]] = candidates[0]
        return keys

    def apply_gender(self, spec: dict, side: str, observed: str | None, earlier: str | None = None) -> None:
        species, masked = _gender_keys(spec["species"])
        fixed = (dex.species(species) or {}).get("gender")
        known = fixed or observed or self.genders.get((side, species)) or self.genders.get((side, masked)) or earlier
        if known:
            spec["gender"] = known

    def completed_turns(self, observed_turn: int = 0) -> int:
        # A pivot precedes this turn's upkeep. A KO replacement can follow it on the same turn.
        return max(self.turn - 1, observed_turn - 1, self.upkeep_turn or 0)

    def turns_on_field(self, key: str, observed_turn: int, active: bool) -> int:
        if key not in self.active_turns:
            # Preserve the existing estimate for an active Pokémon whose entrance precedes the log.
            return max(int(active), self.moves.get(key, 0))
        turns = self.active_turns[key]
        if active and observed_turn > self.turn:
            turns += observed_turn - self.turn if self.turn else 1
        return turns

    def _ability(self, key: str) -> str:
        ability = self.abilities.get(key, "")
        if "gastroacid" in self.observed_volatiles.get(key, ()):
            return ""
        if ability == "neutralizinggas" or self._item_enabled(key, "abilityshield"):
            return ability
        gas = any(self.abilities.get(other) == "neutralizinggas" and
                  "gastroacid" not in self.observed_volatiles.get(other, ()) for other in self.active_slots.values())
        return "" if gas else ability

    def _item_enabled(self, key: str, item: str) -> bool:
        return (self.held_items.get(key) == item and not self.magic_room and
                "embargo" not in self.observed_volatiles.get(key, ()))

    def _lose_item(self, key: str) -> None:
        if self._ability(key) == "unburden":
            # The volatile survives receiving another item. Its native speed modifier
            # checks the currently held item and ability suppression on every use.
            self.move_effects.setdefault(key, {})["unburden"] = _MoveEffect()
        self.held_items[key] = ""
        self.choice_locks.pop(key, None)

    def _change_ability(self, key: str, ability: str) -> None:
        self.move_effects.get(key, {}).pop("unburden", None)
        self.abilities[key] = ability

    def _suppress_ability(self, key: str) -> None:
        # Gastro Acid ends Unburden and suppresses future item-loss triggers until switch-out.
        self.observed_volatiles.setdefault(key, set()).add("gastroacid")
        effects = self.move_effects.setdefault(key, {})
        effects.pop("unburden", None)
        effects["gastroacid"] = _MoveEffect()

    def _executed_move_type(self, key: str, move: str, ability: str) -> str | None:
        """Keep the type at execution, even if weather, typing or ability changes before the request."""
        if move == "weatherball":
            weather = next((w for w in self.field_timers if w in WEATHER_BALL_TYPES), "")
            if any(self._ability(k) in ("cloudnine", "airlock") for k in self.active_slots.values()):
                return None
            if weather in ("raindance", "sunnyday") and ability != "klutz" and self._item_enabled(key, "utilityumbrella"):
                return None
            return WEATHER_BALL_TYPES.get(weather)
        if move == "struggle":
            return "???"
        if move == "terablast" and key in self.tera_types:
            return self.tera_types[key]
        if move == "revelationdance" and self.types.get(key):
            return self.types[key][0]
        data = dex.move(move) or {}
        if ability == "liquidvoice" and data.get("flags", {}).get("sound"):
            return "Water"
        if move not in OWN_TYPE_MOVES:
            if ability == "normalize" and move != "hiddenpower":
                return "Normal"
            if data.get("type") == "Normal":
                return NORMAL_TYPE_ABILITIES.get(ability)
        return None

    def _draws_move(self, parts: list[str], ability: str) -> bool:
        if len(parts) < 5 or parts[2][:2] == parts[4][:2]:
            return False
        effects = self.move_effects.get(self._key(parts[4]), {})
        active = {name for name in REDIRECTION & effects.keys() if effects[name].active_at(self.completed_turns())}
        if not active:
            return False
        user = self._key(parts[2])
        if ability in ("stalwart", "propellertail") or (dex.move(parts[3]) or {}).get("tracksTarget"):
            return False
        if active == {"ragepowder"}:
            types = self.types.get(user, ())
            return "Grass" not in types and ability != "overcoat" and not self._item_enabled(user, "safetygoggles")
        return True

    def _pressure_cost(self, user: str, move: dict, target: str) -> int:
        if not target or target.startswith("["):
            return 0
        kind = move.get("target")
        if (move.get("flags") or {}).get("mustpressure") or kind in ("all", "allAdjacent", "allAdjacentFoes"):
            targets = self.active_slots.values()
        elif kind in ("foeSide", "allySide", "allyTeam", "allies", "self"):
            return 0
        else:
            targets = (self._key(target),)
        return sum(foe[:2] != user[:2] and self._ability(foe) == "pressure" for foe in targets)

    def sleep_time(self, key: str) -> dict[str, int]:
        # A truncated protocol can first show a sleeper about to wake.
        return dict(self.sleep.get(key, {"min": 1, "max": 4, "elapsed": 0}))

    def _record_flinch(self, ident: str, hit: tuple[str, str, dict]) -> None:
        source, target, move = hit
        if target != ident:
            return
        key = self._key(target)
        attacker, defender = self._ability(source), self._ability(key)
        bypass = (move.get("ignoreAbility") or attacker in ("moldbreaker", "teravolt", "turboblaze"))
        if (attacker == "sheerforce" or "dynamax" in self.observed_volatiles.get(key, ()) or
                (self._item_enabled(key, "covertcloak") and defender != "klutz") or
                (defender in ("innerfocus", "shielddust") and (not bypass or self._item_enabled(key, "abilityshield")))):
            return
        self.flinched.add(key)

    def _record_effect(self, tag: str, parts: list[str]) -> None:
        if tag in ("-sidestart", "-sideend"):
            effect = _effect_id(parts[3])
            side = parts[2][:2]
            timers = self.side_starts[side]
            if tag == "-sidestart" and effect == "spikes" and effect in timers:
                # A new layer keeps the original setter. Removal and Court Change act on the entire stack.
                first = timers[effect]
                timers[effect] = replace(first, layers=min(3, first.layers + 1))
                return
            if effect != "spikes" and effect not in SIDE_TIMERS:
                return
        else:
            effect = _effect_id(parts[2])
            timers = self.field_timers
            if tag == "-weather":
                upkeep = "[upkeep]" in parts
                if upkeep and effect in timers:
                    return
                for weather in WEATHERS:
                    timers.pop(weather, None)
                if effect not in WEATHERS:
                    return
                if upkeep:
                    # A truncated log may first reveal the weather at upkeep. Prefer a published start turn.
                    timers[effect] = _EffectStart(self.completed_turns(), estimated_start=True)
                    return
            elif effect in TERRAINS:
                if tag == "-fieldstart":
                    # A new terrain can replace another without a separate end event.
                    for terrain in TERRAINS:
                        timers.pop(terrain, None)
            elif effect != "trickroom":
                return
        if tag in ("-sideend", "-fieldend"):
            timers.pop(effect, None)
            return
        ident = next((p[5:] for p in parts if p.startswith("[of] ")), None)
        if effect == "spikes" and not ident:
            ident = self.last_ident
        if not ident and self.last_actor and self.last_move.get(self.last_actor) == (effect, self.turn):
            if not any(p.startswith("[from] ability:") for p in parts):
                ident = self.last_ident
        source = self._key(ident) if ident else None
        if source is None and self.last_actor in self.last_move:
            source = self.last_actor
        item = self.held_items.get(source) if source is not None else None
        timers[effect] = _EffectStart(self.completed_turns(), item, "[persistent]" in parts,
                                      source_ident=ident, layers=int(effect == "spikes"))

    def _restrict_move(self, key: str, effect: str, parts: list[str]) -> None:
        # Acting after the target's move gives it one more upkeep before the restriction ends.
        acted = key in self.acted
        move = None
        if effect == "encore":
            move = self.last_move.get(key, (None, 0))[0]
            turns = 3 + int(acted)
        elif effect == "disable":
            move = _norm(parts[4])
            turns = 4 + int(acted and "[from] ability: Cursed Body" not in parts)
        else:  # Taunt does not get an extra turn against a fresh switch-in.
            turns = 3 + int(acted and self.entered.get(key) != self.turn)
        self.move_effects.setdefault(key, {})[effect] = _MoveEffect(
            self.completed_turns() + turns, move, override_pending=(effect == "encore" and not acted))

    def _protect(self, key: str, effect: str) -> None:
        now = self.completed_turns()
        effects = self.move_effects.setdefault(key, {})
        previous = effects.get("stall")
        counter = min(729, previous.counter * 3) if previous and previous.active_at(now) else 3
        effects["stall"] = _MoveEffect(now + 2, counter=counter)
        if effect in PROTECT_LIKE:
            # Several different shields all announce "Protect". Detect uses Protect's native condition.
            move = self.last_move.get(key, (effect, 0))[0]
            shield = move if move in PROTECT_LIKE and move != "detect" else effect
            effects[shield] = _MoveEffect(now + 1)

    def active_move_effects(self, key: str, completed: int) -> dict:
        # A mid-turn protocol suffix can confirm a hit without containing a numbered turn.
        result = {"flinch": {"duration": 1}} if key in self.flinched else {}
        for name, effect in self.move_effects.get(key, {}).items():
            state = {}
            if effect.ends_after is not None:
                left = effect.ends_after - completed
                if left <= 0:
                    continue
                state["duration"] = left
            if effect.move:
                state["move"] = effect.move
            if effect.counter:
                state["counter"] = effect.counter
            result[name] = state
        return result

    def feed(self, lines: list[str]) -> LogFacts:
        for raw in revealed_identities(lines):
            if not isinstance(raw, str) or not raw.startswith("|"):
                continue
            parts = raw.split("|")
            tag = parts[1] if len(parts) > 1 else ""
            called = tag == "move" and any(p.startswith(("[from] move:", "[from] ability:")) for p in parts[4:])
            instructed = tag in ("move", "cant") and len(parts) > 2 and parts[2] == self.instructed and not called
            try:
                self._line(tag, parts, called=called, instructed=instructed)
            except Exception:  # noqa: BLE001 - one odd line must not lose the rest
                continue
            if instructed:
                self.instructed = None
            if tag == "move":
                key = self._key(parts[2])
                ability = self._ability(key)
                encore = self.move_effects.get(key, {}).get("encore")
                override = bool(encore and encore.override_pending and encore.move == _norm(parts[3]))
                self.history.record(tag, parts, draws_moves=self._draws_move(parts, ability),
                                    tracks_target=ability in ("stalwart", "propellertail"),
                                    move_type=self._executed_move_type(key, _norm(parts[3]), ability),
                                    fresh_encore=override, regular_queue=self.regular_queue, instructed=instructed)
                if encore and not called and not instructed:
                    encore.override_pending = False
            else:
                self.history.record(tag, parts)
        return self

    def _line(self, tag: str, parts: list[str], *, called: bool, instructed: bool) -> None:
        if tag == "start":
            self.saw_start = True
        if tag in ("switch", "drag", "replace", "faint"):
            self.last_occupants[parts[2].partition(":")[0]] = self._key(parts[2])
        elif tag == "swap" and parts[3] in ("0", "1"):
            source = parts[2].partition(":")[0]
            dest = source[:2] + "ab"[int(parts[3])]
            self.last_occupants[source] = self.last_occupants.get(dest)
            self.last_occupants[dest] = self._key(parts[2])
            occupants = dict(self.active_slots)
            for to_slot, from_slot in ((source, dest), (dest, source)):
                if from_slot in occupants:
                    self.active_slots[to_slot] = occupants[from_slot]
                else:
                    self.active_slots.pop(to_slot, None)
        if tag == "clearpoke":
            self.genders.clear()
            self.saw_start = False
            self.opening_slots.clear()
            for names in self.roster.values():
                names.clear()
        if fact := _protocol_gender(parts):
            side, species, gender = fact
            self.genders[side, species] = gender
        if tag in ("turn", "upkeep", "move", "cant", "switch", "drag"):
            self._new_wish_actor = None
            self._flinch_hit = None
        if tag in ("turn", "upkeep"):
            self.last_actor = None
            self.last_ident = None
            self.instructed = None
            self.flinched.clear()
        if tag in ("move", "cant", "switch", "drag"):
            self.last_ident = parts[2] if tag == "move" else None
            self.last_actor = self._key(parts[2])
            # Called moves and Instruct can run before the Pokémon's own queued order.
            if not called and not instructed:
                self.acted.add(self.last_actor)
            # Glaive Rush ends before the user's next move, even if it flinches.
            self.move_effects.get(self.last_actor, {}).pop("glaiverush", None)
        if tag == "turn":
            new_turn = int(parts[2])
            elapsed = max(0, new_turn - self.turn) if self.turn else 1
            for key in self.active_slots.values():
                self.active_turns[key] = self.active_turns.get(key, 0) + elapsed
                encore = self.move_effects.get(key, {}).get("encore")
                if encore:
                    encore.override_pending = False
            self.turn = new_turn
            self.regular_queue = True
            self.acted.clear()
            self._expire_wishes(self.turn - 1)
        elif tag == "upkeep":
            self.upkeep_turn = self.turn
            self._expire_wishes(self.turn)
        elif tag == "poke":
            self.roster[parts[2]].append(parts[3].split(",")[0])
        elif tag in ("switch", "drag"):
            key = self._key(parts[2])
            self.flinched.discard(key)
            slot = parts[2].partition(":")[0]
            if tag == "switch" and self.saw_start and self.turn == 0:
                self.opening_slots.setdefault(slot, key)
            old = self.active_slots.get(slot) or self.history.slots.get(slot)
            if old:
                self.flinched.discard(old)
                if old != key and old not in self.history.fainted and self._ability(old) == "regenerator":
                    # Check suppression before replacing the occupant and clearing its HP history.
                    leaving = self.history.mon(old)
                    leaving.regenerator_exit = leaving.readings.copy()
                self.move_effects.pop(old, None)
                self.observed_volatiles.pop(old, None)
            self.active_slots[slot] = key
            self.abilities[key] = self.base_abilities.get(key, "")
            tera = self.tera_types.get(key)
            self.types[key] = (tera,) if tera and tera != "Stellar" else dex.types_of(parts[3].split(",")[0])
            self.observed_volatiles.pop(key, None)
            if len(parts) > 4 and "slp" not in parts[4].split():
                self.sleep.pop(key, None)
            self.entered[key] = self.turn
            self.active_turns[key] = 0
            self.moves[key] = 0
            self.last_move.pop(key, None)
            self.choice_locks.pop(key, None)
            self.move_effects.pop(key, None)
            self.paradox_boosts.pop(key, None)
            self.fallen.pop(key, None)
        elif tag == "faint":
            key = self._key(parts[2])
            self.move_effects.pop(key, None)
            self.sleep.pop(key, None)
            self.flinched.discard(key)
            self.active_slots.pop(parts[2].partition(":")[0], None)
        elif tag == "move":
            key = self._key(parts[2])
            move = _norm(parts[3])
            if move in QUEUE_REORDERING_MOVES or any(p.startswith("[from]") for p in parts[4:]):
                self.regular_queue = False
            data = dex.move(move) or {}
            secondary = data.get("secondary") or {}
            if secondary.get("volatileStatus") == "flinch" and secondary.get("chance") == 100 and len(parts) > 4:
                self._flinch_hit = (key, parts[4], data)
            if "[from] ability: Dancer" in parts[4:]:
                # Dancer uses runMove, including its action counter, without spending PP.
                self.moves[key] = self.moves.get(key, 0) + 1
            # A move called by another move or ability does not spend its own PP.
            if not called:
                self.moves[key] = self.moves.get(key, 0) + 1
                self.last_move[key] = (move, self.turn)
                if move != "struggle":
                    if "[from] lockedmove" not in parts[4:]:
                        spent = self.pp_used.setdefault(key, {})
                        pressure = self._pressure_cost(key, data, parts[4] if len(parts) > 4 else "")
                        spent[move] = spent.get(move, 0) + 1 + pressure
                    if self.held_items.get(key) in CHOICE_ITEMS:
                        self.choice_locks.setdefault(key, move)
                    # In a partial log the first forced execution can reveal an unknown Encore move.
                    encore = self.move_effects.get(key, {}).get("encore")
                    if encore and not encore.move and encore.active_at(self.completed_turns()):
                        encore.move = move
            if move == "wish" and self.turn and len(parts) > 4 and parts[4] == parts[2]:
                position = parts[2].partition(":")[0]
                if position in ("p1a", "p1b", "p2a", "p2b") and position not in self.wishes:
                    self.wishes[position] = (key, self.turn)
                    self._new_wish_actor = parts[2]
        elif tag == "-damage" and self._flinch_hit and not any(p.startswith("[from]") for p in parts[4:]):
            # A direct hit reaches the Pokémon. A miss, immunity or hit on a Substitute cannot prove a flinch.
            self._record_flinch(parts[2], self._flinch_hit)
        elif tag == "-status":
            key = self._key(parts[2])
            if parts[3] == "slp":
                rest = "[from] move: Rest" in parts[4:]
                self.sleep[key] = {"min": 3 if rest else 2, "max": 3 if rest else 4, "elapsed": 0}
            else:
                self.sleep.pop(key, None)
        elif tag == "-curestatus":
            self.sleep.pop(self._key(parts[2]), None)
        elif tag == "-cureteam":
            self.sleep = {key: value for key, value in self.sleep.items() if key[:2] != parts[2][:2]}
        elif tag == "-ability":
            key = self._key(parts[2])
            ability = _norm(parts[3])
            if ability != self.abilities.get(key):
                self._change_ability(key, ability)
        elif tag == "-endability":
            # Gen 9 Gastro Acid ends the ability's current effect but retains its identity.
            self._suppress_ability(self._key(parts[2]))
        elif tag == "-activate" and parts[3] in ("Skill Swap", "move: Skill Swap"):
            user = self._key(parts[2])
            other = next((self._key(p[5:]) for p in parts[4:] if p.startswith("[of] ")), None)
            if other:
                gained = _norm(parts[4]) or self.abilities.get(other, "")
                given = _norm(parts[5]) or self.abilities.get(user, "")
                self._change_ability(user, gained)
                self._change_ability(other, given)
        elif tag == "-activate" and parts[3] in ("ability: Mummy", "ability: Lingering Aroma"):
            self._change_ability(self._key(parts[4]), _norm(parts[3].removeprefix("ability: ")))
        elif tag == "-terastallize":
            key = self._key(parts[2])
            self.tera_types[key] = parts[3]
            if parts[3] != "Stellar":
                self.types[key] = (parts[3],)
        elif tag == "-fail":
            if parts[2] == self._new_wish_actor:
                # Only undo a newly recorded attempt, never the earlier Wish that blocked a repeat.
                self.wishes.pop(parts[2].partition(":")[0], None)
                self._new_wish_actor = None
            key = self._key(parts[2])
            move, turn = self.last_move.get(key, ("", -1))
            if key == self.last_actor and turn == self.turn and move in PROTECT_LIKE:
                self.move_effects.get(key, {}).pop("stall", None)
        elif tag == "-heal" and "[from] move: Wish" in parts[4:]:
            self.wishes.pop(parts[2].partition(":")[0], None)
        elif tag == "cant":
            key = self._key(parts[2])
            self.moves[key] = self.moves.get(key, 0) + 1
            if not instructed and (encore := self.move_effects.get(key, {}).get("encore")):
                encore.override_pending = False
            if parts[3] == "flinch":
                # BeforeMove reports the flinch. Its one-turn volatile expires at residual.
                self.flinched.add(key)
            elif parts[3] == "slp":
                sleep = self.sleep_time(key)
                step = 2 if self._ability(key) == "earlybird" else 1
                self.sleep[key] = {"min": max(1, sleep["min"] - step), "max": max(1, sleep["max"] - step),
                                   "elapsed": sleep["elapsed"] + step}
        elif tag == "-singlemove" and _effect_id(parts[3]) == "glaiverush":
            # Only the success event grants the native, untimed condition.
            self.move_effects.setdefault(self._key(parts[2]), {})["glaiverush"] = _MoveEffect()
        elif tag == "-singleturn":
            effect = _effect_id(parts[3])
            if effect == "instruct":
                self.instructed = parts[2]
            elif effect in PROTECT_LIKE or effect in ("quickguard", "wideguard"):
                self._protect(self._key(parts[2]), effect)
            elif effect in REDIRECTION:
                self.move_effects.setdefault(self._key(parts[2]), {})[effect] = _MoveEffect(self.completed_turns() + 1)
        elif tag == "-enditem":
            if self.history.chewing != parts[2]:
                self._lose_item(self._key(parts[2]))
        elif tag == "-item":
            key, item = self._key(parts[2]), _norm(parts[3])
            if self.held_items.get(key) and any(
                source in parts[4:] for source in ("[from] move: Trick", "[from] move: Switcheroo")
            ):
                self._lose_item(key)
            if any(source in parts[4:] for source in ("[from] ability: Magician", "[from] move: Bestow")):
                donor = next((p[5:] for p in parts[4:] if p.startswith("[of] ")), None)
                if donor:
                    self._lose_item(self._key(donor))
            if self.held_items.get(key) != item:
                self.choice_locks.pop(key, None)
            self.held_items[key] = item
        elif tag == "-activate" and parts[3] == "ability: Symbiosis":
            recipient = next((self._key(p[5:]) for p in parts[5:] if p.startswith("[of] ")), None)
            if recipient:
                self._lose_item(self._key(parts[2]))
                self.held_items[recipient] = _norm(parts[4])
        elif tag == "-activate" and parts[3] in ("ability: Protosynthesis", "ability: Quark Drive"):
            self.paradox_boosts[self._key(parts[2])] = {
                "id": _norm(parts[3].removeprefix("ability: ")), "fromBooster": "[fromitem]" in parts[4:],
            }
        elif tag == "-start":
            key, effect = self._key(parts[2]), _effect_id(parts[3])
            if effect == "typechange" and len(parts) > 4:
                self.types[key] = tuple(parts[4].split("/"))
            elif effect == "typeadd" and len(parts) > 4:
                self.types[key] = (*self.types.get(key, ()), parts[4])
            if effect == "gastroacid":
                self._suppress_ability(key)
            elif effect in ("embargo", "dynamax"):
                self.observed_volatiles.setdefault(key, set()).add(effect)
            if effect in ("encore", "taunt", "disable"):
                self._restrict_move(key, effect, parts)
            for ability in PARADOX_ABILITIES:
                if effect.startswith(ability) and (stat := effect[len(ability):]) in STATS:
                    boost = self.paradox_boosts.setdefault(key, {"id": ability, "fromBooster": False})
                    boost["bestStat"] = stat
            if effect.startswith("fallen") and effect[6:] in ("1", "2", "3", "4", "5"):
                self.fallen[key] = int(effect[6:])
        elif tag == "-end":
            key, effect = self._key(parts[2]), _effect_id(parts[3])
            self.observed_volatiles.get(key, set()).discard(effect)
            self.move_effects.get(key, {}).pop(effect, None)
            if effect in PARADOX_ABILITIES:
                self.paradox_boosts.pop(key, None)
            elif effect.startswith("fallen"):
                self.fallen.pop(key, None)
        elif tag in ("-sidestart", "-sideend", "-weather", "-fieldstart", "-fieldend"):
            if tag in ("-fieldstart", "-fieldend") and _effect_id(parts[2]) == "magicroom":
                self.magic_room = tag == "-fieldstart"
            self._record_effect(tag, parts)
        elif tag == "-swapsideconditions":
            self.side_starts["p1"], self.side_starts["p2"] = self.side_starts["p2"], self.side_starts["p1"]

    def _expire_wishes(self, completed_turn: int) -> None:
        # A full-HP or fainted recipient produces no heal line. Gen 9's 8-bit timer
        # also leaves a Wish pending if the cast turn is a multiple of 256.
        for slot, (_, cast_turn) in list(self.wishes.items()):
            if completed_turn > cast_turn and cast_turn % 256 != 0:
                del self.wishes[slot]


def _status(value: Any) -> str | None:
    text = str(value or "").lower()
    return text if text in ("brn", "par", "psn", "tox", "slp", "frz") else None


def without_spent_openers(template: dict, obs: dict) -> dict:
    """Remove spent first-action moves from fallback menus while preserving a legal joint choice."""
    def opener(option: dict) -> bool:
        return option.get("type") == "move" and _norm(option.get("move_id")) in ("fakeout", "firstimpression")

    slots = list(actions.slots_of(template))
    affected = [i for i, slot in enumerate(slots) if any(opener(o) for o in actions.options_of(slot))]
    team = obs.get("team")
    if not affected or not isinstance(team, dict):
        return template
    facts = LogFacts().feed(obs.get("protocol_log") or [])
    keys = {_norm(mon.get("species")): key for key, mon in team.items() if isinstance(mon, dict)}
    active = observation.active_pokemon(obs)
    for i in affected:
        slot = slots[i]
        number = slot.get("slot", i)
        mon = active[number] if number in range(len(active)) else slot.get("active")
        if not isinstance(mon, dict) or not facts.moves.get(keys.get(_norm(mon.get("species")))):
            continue
        usable = [option for option in actions.options_of(slot) if not opener(option)]
        if usable:
            slots[i] = {**slot, "options": usable}
            # Two locked allies may share their only reserve. One must still use its locked move.
            if actions.fallback_turn({**template, "slots": slots}) is None:
                slots[i] = slot
    return {**template, "slots": slots}


def _boosts(mon: dict) -> dict:
    return {
        k: int(v)
        for k, v in (mon.get("boosts") or {}).items()
        if k in (*STATS, "accuracy", "evasion") and v not in (None, "")
    }


def _effect_markers(raw: Any, starts: dict) -> dict:
    if raw is None:
        return dict.fromkeys(starts)
    if isinstance(raw, dict):
        active = raw
    elif isinstance(raw, str):
        active = {raw: None}
    elif isinstance(raw, list):
        active = dict.fromkeys(name for name in raw if isinstance(name, str))
    else:
        return {}
    return {_effect_id(name): value for name, value in active.items() if isinstance(name, str)}


def _remaining_effects(
    raw: Any, timers: dict[str, _EffectStart], effects: set[str], completed: int,
) -> dict[str, int]:
    """Use the observation for presence and the public activation event for timing and the setter's item."""
    result = {}
    for effect, marker in _effect_markers(raw, timers).items():
        if effect not in effects:
            continue
        start = timers.get(effect)
        if start is None or (start.estimated_start and type(marker) is int):
            # The platform's numeric marker is the activation turn, including zero for a lead's ability.
            after = max(0, marker - 1) if type(marker) is int else completed
            start = _EffectStart(after)
        if left := start.remaining(effect, completed, raw is not None):
            result[effect] = left
    return result


def condition_sources(timers: dict, active: dict, sides: list[dict]) -> dict:
    sources = {}
    positions = {
        mon["key"]: (side, index)
        for side, team in enumerate(sides) for index, mon in enumerate(team["mons"])
        if mon.get("key") and mon.get("rosterSource") != "preview_guess"
    }
    for effect in active:
        start = timers.get(effect)
        ident = start.source_ident if start else None
        if not ident or ident.partition(":")[0] not in ("p1a", "p1b", "p2a", "p2b"):
            continue
        position = positions.get(LogFacts._key(ident))
        if position is not None:
            side, index = position
            sources[effect] = {"side": side, "index": index, "slot": "ab".index(ident[2])}
    return sources


def restore_conditions(state: dict, obs: dict, facts: LogFacts) -> bool:
    """Restore field, side and slot conditions from the current observation and executed events."""
    sides = state["sides"]
    mine = sides[0]["mons"][0]["key"][:2]
    theirs = "p2" if mine == "p1" else "p1"
    completed = facts.completed_turns(state["turn"])
    fields = obs.get("fields")
    weather = _remaining_effects(obs.get("weather"), facts.field_timers, WEATHERS, completed)
    terrain = _remaining_effects(obs.get("terrain", fields), facts.field_timers, TERRAINS, completed)
    room = _remaining_effects(fields, facts.field_timers, {"trickroom"}, completed)
    weather_id, weather_left = next(iter(weather.items()), (None, 0))
    terrain_id, terrain_left = next(iter(terrain.items()), (None, 0))
    state.update(weather=weather_id, weatherLeft=weather_left, terrain=terrain_id, terrainLeft=terrain_left,
                 trickRoom=room.get("trickroom", 0))
    state.pop("fieldSources", None)
    if sources := condition_sources(facts.field_timers, {**weather, **terrain, **room}, sides):
        state["fieldSources"] = sources
    for spec, prefix, field in zip(sides, (mine, theirs), ("side_conditions", "opponent_side_conditions")):
        raw, starts = obs.get(field), facts.side_starts[prefix]
        spec["conditions"] = _remaining_effects(raw, starts, SIDE_TIMERS, completed)
        markers = _effect_markers(raw, starts)
        if "spikes" in markers:
            # For Spikes the published number is the layer count, even in a partial protocol.
            marker = markers["spikes"]
            layers = starts["spikes"].layers if "spikes" in starts else 1
            if type(marker) is int:
                layers = max(0, min(3, marker))
            if layers:
                spec["conditions"]["spikes"] = {"layers": layers}
        spec.pop("conditionSources", None)
        spec.pop("wishes", None)
        if sources := condition_sources(starts, spec["conditions"], sides):
            spec["conditionSources"] = sources
    for position, (source, cast_turn) in facts.wishes.items():
        side = sides[0 if position[:2] == mine else 1]
        source_index = next((i for i, mon in enumerate(side["mons"]) if mon["key"] == source), None)
        if source_index is None:
            return False
        side.setdefault("wishes", []).append({
            "slot": "ab".index(position[2]), "sourceIndex": source_index, "castTurn": cast_turn,
        })
    return True


def restore_request_moves(ours: list[dict], obs: dict, reported: list) -> None:
    for mon, moves in zip(ours[:2], observation.available_moves(obs)):
        # Only our active request publishes exact PP. A missing move may be temporarily disabled.
        usable = {_norm(m.get("id") or m.get("move_id")): m for m in moves if m.get("id") or m.get("move_id")}
        mon["currentPP"] = {mid: m["current_pp"] for mid, m in usable.items() if type(m.get("current_pp")) is int}
        if usable and not any(reported):
            mon["requestMoves"] = list(usable)
            encore = mon["moveEffects"].get("encore")
            if encore and not encore.get("move") and len(usable) == 1 and "struggle" not in usable:
                encore["move"] = next(iter(usable))


def restore_genders(sides: list[dict], obs: dict, facts: LogFacts, preview: dict | None = None) -> None:
    for side, field, slots, preview_roster in (
        (sides[0], "team", observation.active_pokemon(obs), observation.your_roster(preview or {})),
        (sides[1], "opponent_team", observation.opponent_active_pokemon(obs), observation.opponent_roster(preview or {})),
    ):
        roster = obs.get(field) or {}
        active = _roster_genders(slots)
        earlier = _roster_genders(preview_roster)
        for mon in side["mons"]:
            key = mon["key"]
            species = _norm(mon["set"]["species"])
            current = gender_code((roster.get(key) or {}).get("gender")) or active.get(species)
            facts.apply_gender(mon["set"], key[:2], current, earlier.get(species))


def opponent_benches(confirmed: list[dict], facts: LogFacts, cards: list[dict],
                     preview: dict | None, groups: list[dict]) -> list[dict]:
    if len(confirmed) >= BRING:
        return []
    prefix = confirmed[0]["key"][:2]
    observed = {m["key"]: _norm(m["set"]["species"]) for m in confirmed}
    known = set(observed.values())
    sheet = observation.opponent_roster(preview or {})
    public = list(dict.fromkeys([*facts.roster[prefix], *(m["species"] for m in sheet if m.get("species"))]))
    aliases = bench.drafted_forms(sheet or [{"species": n} for n in public], cards, "theirs")
    families = {_gender_keys(s)[1] for s in known}
    explicit = {_gender_keys(n)[1]: n for n in public if "*" not in n and _gender_keys(n)[1] != _norm(n) + "*"}
    earlier = _roster_genders(sheet)
    drafted = {_norm(c["species"]): c for c in cards if c.get("_owner") == "theirs" and c.get("moves")}
    reserves = {}
    for name in public:
        resolved = aliases.get(_norm(name), name)
        if "*" in resolved:
            resolved = explicit.get(_norm(name) + "*", resolved)
        card = drafted.get(_norm(resolved)) or _card_for(resolved, cards)
        if card is None:
            continue
        species, family = _gender_keys(card["species"])
        if family in families:
            continue
        families.add(family)
        spec = _set_of(card, "theirs")
        facts.apply_gender(spec, prefix, None, earlier.get(species) or earlier.get(_norm(name)))
        reserves[species] = {"set": spec, "rosterSource": "preview_guess", "hpFrac": 1.0,
                             "fainted": False, "status": None, "boosts": {}, "itemConsumed": False,
                             "moveActions": 0, "choiceLock": None, "species": species,
                             "key": f"{prefix}: {card['species']}", "terastallized": None}

    def identity(key: str) -> str:
        return observed.get(key) or _norm(key.partition(": ")[2])

    leads = {identity(key) for slot, key in facts.opening_slots.items() if slot.startswith(prefix)}
    required = {identity(key) for key in facts.entered if key.startswith(prefix + ":")}
    ranked = bench.rank(known, set(reserves), required, leads, groups, BRING)
    return [{"weight": w, "reserves": [reserves[s] for s in team]} for team, w in ranked]


def build_state(
    obs: dict, cards: list[dict], *, seed: int | None = None, committed_moves: dict | None = None,
    preview: dict | None = None, orders_by_turn: dict | None = None, opening_groups: list[dict] | None = None,
) -> dict | None:
    """The search request for this observation, or ``None`` when the board cannot be rebuilt faithfully.

    We are always side 0. The first opponent roster is the most likely retained team. Alternative
    benches replace only unrevealed members; public state and history keep the same positions.
    """
    team = obs.get("team") or {}
    foe_team = obs.get("opponent_team") or {}
    if not team or not isinstance(team, dict):
        return None
    known_cards = {
        key: _card_for(mon.get("species"), cards)
        for roster in (team, foe_team) for key, mon in roster.items() if isinstance(mon, dict)
    }
    initial_items = {
        key: _norm(card["item"]) for key, card in known_cards.items() if card and card.get("item") is not None
    }
    abilities = {key: _norm(card.get("ability")) for key, card in known_cards.items() if card}
    facts = LogFacts(initial_items, abilities).feed(obs.get("protocol_log") or [])
    turn = max(facts.turn, int(obs.get("turn") or 1))
    if committed_moves is None:
        committed_moves = (orders_by_turn or {}).get(turn)
    completed = facts.completed_turns(turn)
    wish_sources = {source for source, _ in facts.wishes.values()}
    stable = zlib.crc32(str(obs.get("battle_tag") or "").encode())

    active_ours = observation.active_pokemon(obs)
    active_theirs = observation.opponent_active_pokemon(obs)
    switches = observation.available_switches(obs)
    bench_species = {
        _norm(o.get("species")) for slot in switches for o in (slot or []) if isinstance(o, dict)
    }

    def entry(key: str, value: dict, is_ours: bool) -> dict | None:
        card = known_cards[key]
        if card is None:
            return None
        health = observed_hp(value, ours=is_ours) or {"hpFrac": 0.0, "fainted": True}
        spec = _set_of(card, "ours" if is_ours else "theirs")
        held = facts.held_items.get(key, "")
        observed_item = _norm(value.get("item"))
        if (observed_item and observed_item != "unknownitem") or (is_ours and "item" in value):
            held = observed_item
        last = facts.last_move.get(key)
        status = _status(value.get("status"))
        ability = _norm(value.get("ability"))
        return {
            "set": spec,
            "rosterSource": "observation",
            "currentAbility": ability if ability and ability != "unknownability" else facts.abilities.get(key),
            "currentItem": held,
            **health,
            "status": status,
            **({"sleepTime": facts.sleep_time(key)} if not health["fainted"] and status == "slp" else {}),
            "boosts": _boosts(value),
            "itemConsumed": not held,
            "moveActions": facts.moves.get(key, 0),
            "lastMove": last[0] if last else None,
            "ppUsed": facts.pp_used.get(key, {}),
            "choiceLock": facts.choice_locks.get(key) if held in CHOICE_ITEMS else None,
            "moveEffects": facts.active_move_effects(key, completed),
            "paradoxBoost": facts.paradox_boosts.get(key),
            "fallen": facts.fallen.get(key, 0),
            "species": _norm(value.get("species")),
            "key": key,
            "wasActive": bool(value.get("active")),
            "terastallized": _tera_type(value),
        }

    def side_mons(
        team_map: dict, active: list, is_ours: bool
    ) -> tuple[list[dict] | None, list[bool]]:
        built = {
            k: entry(k, v, is_ours) for k, v in team_map.items() if isinstance(v, dict)
        }
        if any(m is None for m in built.values()):
            return None, []
        positions = facts.position_keys(team_map, active)
        if None in positions or positions[0] == positions[1]:
            return None, []
        ordered = [built.pop(key) for key in positions]
        forced = [mon["fainted"] for mon in ordered]
        rest = list(built.values())
        if is_ours:
            # A revealed Wish caster was also brought, even if it is currently an unavailable switch.
            rest = [m for m in rest if m["species"] in bench_species or m["fainted"]
                    or m["key"] in facts.entered or m["key"] in wish_sources]
        mons = ordered + rest
        for i, mon in enumerate(mons):
            mon["activeTurns"] = facts.turns_on_field(mon["key"], turn, i < 2 and not mon["fainted"])
        return (mons[:BRING], forced) if len(mons) >= 2 else (None, [])

    ours, ours_empty = side_mons(team, active_ours, True)
    foes, foes_empty = side_mons(foe_team, active_theirs, False)
    if not ours or not foes or len(ours) < 2 or len(foes) < 2:
        return None
    benches = opponent_benches(foes, facts, cards, preview, opening_groups or [])
    if benches:
        foes.extend(benches[0]["reserves"])
    # an empty active slot is a pending replacement only if a living body waits on the bench
    def pending(mons: list[dict], empty: list[bool]) -> list[bool]:
        bench = any(not m["fainted"] for m in mons[2:])
        return [bool(e and bench) for e in empty] + [False] * (2 - len(empty))

    reported = observation.force_switch(obs)
    restore_request_moves(ours, obs, reported)
    force_ours = pending(ours, ours_empty)
    for slot, flag in enumerate(reported[:2]):
        if isinstance(flag, bool):
            force_ours[slot] = flag
    pivot = facts.upkeep_turn != facts.turn and any(
        flag and not mon["fainted"] for flag, mon in zip(force_ours, ours)
    )
    # An opposing KO waits until after the pivot, the remaining actions and end-of-turn effects.
    force_theirs = [False, False] if pivot else pending(foes, foes_empty)
    if all(m["fainted"] for m in ours[:2]) or all(m["fainted"] for m in foes[:2]):
        if not (any(force_ours) or any(force_theirs)):
            return None

    state = {
        "turn": turn,
        "seed": seed if seed is not None else (stable ^ (facts.turn * 7919)) & 0xFFFFFFFF,
        "forceSwitch": {"ours": force_ours, "theirs": force_theirs},
        "sides": [{"mons": ours}, {"mons": foes}],
    }
    if len(benches) > 1:
        state["opponentBenches"] = benches
    restore_genders(state["sides"], obs, facts, preview)
    facts.history.apply(state, committed_moves, orders_by_turn)
    if not restore_conditions(state, obs, facts):
        return None
    if pivot:
        # Even when no moves remain, this turn's residual effects still have to run.
        state["pendingMoves"] = []
        for side, mons in enumerate((ours, foes)):
            for slot, mon in enumerate(mons[:2]):
                if side == 0 and force_ours[slot]:
                    last = facts.last_move.get(mon["key"])
                    if mon["key"] == facts.last_actor and last and last[1] == facts.turn:
                        # A reflected Parting Shot can pivot after the reflector's own queued move.
                        mon.setdefault("switchMove", last[0])
                    continue
                if mon["fainted"] or mon["key"] in facts.acted:
                    continue
                order = {"side": side, "slot": slot}
                if side == 0 and committed_moves:
                    choice = committed_moves.get(mon["key"]) or committed_moves.get(mon["species"])
                    if choice:
                        order.update(move=choice["move_id"], target=choice.get("target", 0))
                state["pendingMoves"].append(order)
    return state


# -- from the engine's answer back to the server's action ---------------------------------------


def to_action(plan: dict, template: dict) -> dict | None:
    """The engine's slots as a ``doubles_turn`` action, only if every part is one the template offers."""
    slots = {s.get("slot", i): s for i, s in enumerate(actions.slots_of(template))}
    action: dict[str, Any] = {"type": "doubles_turn"}
    taken: set[str] = set()
    for part in plan.get("slots", []):
        number = part.get("slot")
        slot = slots.get(number)
        if slot is None:
            return None
        kind = part.get("type")
        if kind == "pass":
            if not actions.has_pass(slot):
                return None
            action[f"slot_{number}"] = dict(actions.PASS)
        elif kind == "switch":
            want = _norm(part.get("species"))
            match = next(
                (s for s in actions.switches_of(slot) if _norm(s.get("species")) == want), None
            )
            choice = actions.switch_choice(match) if match else None
            if choice is None or choice["species"] in taken:
                return None
            taken.add(choice["species"])
            action[f"slot_{number}"] = choice
        elif kind == "move":
            move_id = _norm(part.get("move_id"))
            match = next((m for m in actions.moves_of(slot) if _norm(m.get("move_id")) == move_id), None)
            if match is None:
                return None
            choice = {"type": "move", "move_id": match["move_id"]}
            targets = [t for t in (match.get("targets") or []) if isinstance(t, int)]
            wanted = part.get("target", 0)
            if targets and wanted not in targets:
                return None
            if wanted and targets:
                choice["target"] = wanted
            action[f"slot_{number}"] = choice
        else:
            return None
    return action if "slot_0" in action and "slot_1" in action else None


def lineup_request(ours: list[list[dict]], theirs: list[tuple[list[dict], float]], cards: list[dict]) -> dict | None:
    """The engine request for candidate lineups. Each lineup is four cards, leads first.
    ``None`` when any card lacks a full set."""
    def mons(card_list: list[dict], owner: str) -> list[dict] | None:
        out = []
        for card in card_list:
            full = _card_for(card.get("species"), cards)
            if full is None:
                return None
            out.append({"set": _set_of(full, owner, card.get("gender"))})
        return out

    our_sets = [mons(lineup, "ours") for lineup in ours]
    their_sets = [(mons(lineup, "theirs"), weight) for lineup, weight in theirs]
    if any(m is None for m in our_sets) or not their_sets or any(m is None for m, _ in their_sets):
        return None
    return {"ours": our_sets, "theirs": [{"mons": m, "w": w} for m, w in their_sets], "rolls": 60, "depth": 14}


def apply_preview_genders(request: dict, obs: dict, seat_position: int | None) -> None:
    """Use only information already visible when the four-Pokémon lineups are evaluated."""
    facts = LogFacts().feed(obs.get("protocol_log") or [])
    ours, theirs = {0: ("p1", "p2"), 1: ("p2", "p1")}.get(seat_position, ("", ""))
    for side, teams, roster in (
        (ours, request["ours"], observation.your_roster(obs)),
        (theirs, [entry["mons"] for entry in request["theirs"]], observation.opponent_roster(obs)),
    ):
        by_species = _roster_genders(roster)
        for team in teams:
            for mon in team:
                spec = mon["set"]
                facts.apply_gender(spec, side, by_species.get(_norm(spec["species"])))
