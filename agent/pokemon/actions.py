"""Reading the Pokémon action templates GameAPI sends.

``pokemon_vgc_doubles_draft`` has three decision shapes:

``draft pick``
    Enumerated in ``state.legal_actions``, each entry carrying ready-made
    ``input`` arguments. There is nothing to build — choose one (and the
    server's action list is already filtered to what is legal).
``select_lineup``
    Team Preview. One legal action whose ``input['action']`` is a *template*:
    submit 4 of your 6, of which the first 2 lead the battle.
``doubles_turn``
    One legal action whose ``input['action']`` is a template with one entry
    per active slot; each slot's ``options`` lists that slot's moves,
    available switches and ``pass``.

Everything here reads from plain dicts, so it can be exercised offline against
recorded states without a game server. **Nothing here raises.** A raised
decision stops that match's worker process and hands the rest of the battle to
the server's auto-play, so every reader returns empty on an unexpected shape
and lets the caller degrade to something legal.
"""

from __future__ import annotations

from typing import Any

from . import dex, observation

PASS: dict[str, Any] = {"type": "pass"}


def _dicts(value: Any) -> list[dict]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def template_of(action: Any) -> dict:
    """The action template inside a ``LegalAction``, or ``{}`` if this action
    isn't a structured one (an ordinary enumerated move, or a draft pick)."""
    payload = getattr(action, "input", None)
    if not isinstance(payload, dict):
        return {}
    template = payload.get("action")
    return template if isinstance(template, dict) else {}


def template_type(action: Any) -> str | None:
    """``'select_lineup'``, ``'doubles_turn'``, or ``None`` for an ordinary
    enumerated action whose ``input`` is already a finished ``play_action``
    argument set."""
    kind = template_of(action).get("type")
    return kind if isinstance(kind, str) else None


def roster_of(template: dict) -> list[str]:
    """The 6 species available to bring, in template order."""
    roster = template.get("roster")
    if not isinstance(roster, list):
        return []
    return [s for s in roster if isinstance(s, str) and s]


def slots_of(template: dict) -> list[dict]:
    """The active slots of a ``doubles_turn`` template, in slot order."""
    return _dicts(template.get("slots"))


def options_of(slot: dict) -> list[dict]:
    return _dicts(slot.get("options"))


def _without_targets(option: dict, excluded: set[int]) -> dict | None:
    if option.get("type") != "move":
        return option
    details = _dicts(option.get("target_options"))
    targets = option.get("targets")
    if not isinstance(targets, list) or not targets:
        targets = [entry.get("target") for entry in details]
        if not targets:
            return option  # Automatic or implicit target.
    kept = [t for t in targets if type(t) is int and t not in excluded]
    if not kept:
        return None
    if kept == option.get("targets") and all(entry.get("target") in kept for entry in details):
        return option
    filtered = {**option, "targets": kept}
    if details:
        filtered["target_options"] = [entry for entry in details if entry.get("target") in kept]
    return filtered


def _restrict_slot(slots: list[dict], i: int, options: list[dict]) -> None:
    slot = slots[i]
    if options and options != options_of(slot):
        slots[i] = {**slot, "options": options}
        # Two slots may share their only reserve. Always keep a jointly legal choice.
        if len(slots) == 2 and fallback_turn({"slots": slots}) is None:
            slots[i] = slot


def with_live_targets(template: dict, obs: dict) -> dict:
    """Offer live targets and keep deliberate attacks off our partner whenever a legal pair exists."""
    slots = slots_of(template)
    # The template can still identify our empty slot when the observation is incomplete.
    occupants = {
        slot["board_position"]: slot["active"]
        for slot in slots
        if slot.get("board_position") in (-1, -2) and "active" in slot
    }
    for sign, active in ((-1, observation.active_pokemon(obs)), (1, observation.opponent_active_pokemon(obs))):
        for position, mon in enumerate(active, 1):
            occupants[sign * position] = mon
    empty = {
        position
        for position, mon in occupants.items()
        if mon is None or isinstance(mon, dict) and (
            mon.get("fainted") or mon.get("current_hp") == 0 or mon.get("current_hp_fraction") == 0
        )
    }
    # Remove partner attacks first, so relaxing an empty-target restriction cannot restore them.
    for i, slot in enumerate(slots):
        partner = -2 if slot.get("slot", i) == 0 else -1
        offered = [choice for opt in options_of(slot) if (choice := _without_targets(opt, set())) is not None]
        slots[i] = {**slot, "options": offered}
        safe = []
        for option in offered:
            if option.get("type") == "move" and not dex.can_target_partner(option):
                option = _without_targets(option, {partner})
            if option is not None:
                safe.append(option)
        _restrict_slot(slots, i, safe)
    if empty:
        for i, slot in enumerate(slots):
            live = [choice for opt in options_of(slot) if (choice := _without_targets(opt, empty)) is not None]
            # A locked Helping Hand can be required even if the partner's position is empty.
            _restrict_slot(slots, i, live)
    return {**template, "slots": slots}


def moves_of(slot: dict) -> list[dict]:
    return [o for o in options_of(slot) if o.get("type") == "move"]


def switches_of(slot: dict) -> list[dict]:
    return [o for o in options_of(slot) if o.get("type") == "switch"]


def has_pass(slot: dict) -> bool:
    return any(o.get("type") == "pass" for o in options_of(slot))


def target_for(move: dict) -> int | None:
    """The target to send with a move, or ``None`` to omit the field.

    Targets are seat-relative: positive numbers are opponents, so they are
    preferred; a move with no targets at all takes none.
    """
    targets = move.get("targets")
    if not isinstance(targets, list):
        return None
    seats = [t for t in targets if isinstance(t, int) and not isinstance(t, bool)]
    if not seats:
        return None
    opponents = [t for t in seats if t > 0]
    return opponents[0] if opponents else seats[0]


def move_choice(move: dict) -> dict | None:
    move_id = move.get("move_id")
    if not isinstance(move_id, str) or not move_id:
        return None
    choice: dict[str, Any] = {"type": "move", "move_id": move_id}
    target = target_for(move)
    if target is not None:
        choice["target"] = target
    return choice


def switch_choice(switch: dict) -> dict | None:
    species = switch.get("species")
    if not isinstance(species, str) or not species:
        return None
    return {"type": "switch", "species": species}


def only_switch_turn(template: dict) -> dict | None:
    """Return the forced pair when each slot has a single switch or pass."""
    slots = slots_of(template)
    options = [options_of(slot) for slot in slots]
    if len(options) != 2 or any(len(opts) != 1 for opts in options):
        return None
    kinds = {opts[0].get("type") for opts in options}
    if "switch" in kinds and kinds <= {"switch", "pass"}:
        return fallback_turn(template)
    return None


def fallback_turn(template: dict) -> dict | None:
    """Fill both slots from the offered options, including asymmetric forced switches."""
    options = {}
    for index, slot in enumerate(slots_of(template)):
        number = slot.get("slot", index)
        choices = [move_choice(move) for move in moves_of(slot)]
        choices.extend(switch_choice(switch) for switch in switches_of(slot))
        if has_pass(slot):
            choices.append(dict(PASS))
        options[number] = [choice for choice in choices if choice is not None]
    for left in options.get(0, []):
        for right in options.get(1, []):
            if left.get("species") and left["species"] == right.get("species"):
                continue
            return {"type": "doubles_turn", "slot_0": left, "slot_1": right}
    return None
