"""Public protocol evidence for native Gen 9 battle history."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from . import dex

# Gen 9 charges these HP costs through Battle.directDamage, which leaves hurtThisTurn alone.
SELF_HP_COST = {"bellydrum", "clangoroussoul", "curse", "filletaway", "shedtail", "substitute"}
# The queue picks an internal foe slot for these moves even though the player did not select one.
AUTO_FOE_TARGET = {"allAdjacent", "allAdjacentFoes", "foeSide", "allies", "randomNormal", "scripted"}
# These contact effects deal their damage inside the native hit, before useMove returns.
CONTACT_DAMAGE = {"[from] ability: Rough Skin", "[from] ability: Iron Barbs",
                  "[from] ability: Aftermath", "[from] item: Rocky Helmet"}


def team_key(ident: str) -> str:
    head, _, name = ident.partition(": ")
    return f"{head[:2]}: {name}"


def _slot(ident: str) -> str:
    slot = ident.partition(": ")[0]
    return slot if slot in ("p1a", "p1b", "p2a", "p2b") else ""


def revealed_identities(lines: list[str]) -> list[str]:
    """Apply an Illusion reveal back to the entrance of that particular stint."""
    if not any(isinstance(line, str) and line.startswith("|replace|") for line in lines):
        return lines
    known = {}
    result = list(lines)
    for i in reversed(range(len(result))):
        if not isinstance(result[i], str):
            continue
        parts = result[i].split("|")
        if len(parts) < 3:
            continue
        tag, slot = parts[1], _slot(parts[2])
        if slot and tag == "replace":
            known[slot] = parts[2].partition(": ")[2]
        if slot and tag == "swap" and len(parts) > 3 and parts[3] in ("0", "1"):
            dest = slot[:2] + "ab"[int(parts[3])]
            known[slot], known[dest] = known.get(dest), known.get(slot)
        for j in range(2, len(parts)):
            token = parts[j].removeprefix("[of] ")
            name = known.get(_slot(token))
            if name:
                parts[j] = parts[j].removesuffix(token) + _slot(token) + ": " + name
        result[i] = "|".join(parts)
        if tag in ("switch", "drag"):
            known.pop(slot, None)
    return result


def _hp(text: str) -> tuple[int, int] | None:
    value = text.split(" ", 1)[0]
    if value == "0":
        return (0, 0)
    left, _, right = value.partition("/")
    if left.isdecimal() and right.isdecimal() and 0 <= int(left) <= int(right) and int(right):
        return int(left), int(right)
    return None


def _set_targets(fields: dict, locs: Iterable[int]) -> None:
    positions = sorted(set(locs))
    fields.pop("lastMoveTargetLoc", None)
    fields.pop("possibleTargetLocs", None)
    if len(positions) == 1:
        fields["lastMoveTargetLoc"] = positions[0]
    elif positions:
        fields["possibleTargetLocs"] = positions


@dataclass
class _EncoreSlots:
    """Positions available when the original command was queued, before Encore chose a new recipient."""
    own: int
    partner: list[int]
    foes: list[int]
    regular_queue: bool

    def could_be_queued(self, move: str) -> bool:
        # Even Prankster Encore is at most +1. Protect (+4), for instance, would already have run.
        return not self.regular_queue or dex.move_priority(move) <= 1

    def original_targets(self, move: str, *, automatic: bool = False) -> list[int]:
        kind = (dex.move(move) or {}).get("target")
        if kind in ("self", "all", "allySide", "allyTeam"):
            return [self.own]
        if kind == "adjacentAlly":
            return self.partner or [0]
        if kind == "adjacentAllyOrSelf":
            return [self.own] if automatic else [self.own, *self.partner]
        if automatic or kind in AUTO_FOE_TARGET or kind == "adjacentFoe":
            return self.foes or [1]
        if kind in ("normal", "any"):
            return [*self.partner, *self.foes]
        return [self.own, *self.partner, *self.foes]


@dataclass
class _Mon:
    fields: dict = field(default_factory=dict)
    used: set[str] = field(default_factory=set)
    readings: list = field(default_factory=list)
    regenerator_exit: list = field(default_factory=list)
    last_order: tuple[int, str] | None = None
    encore_slots: _EncoreSlots | None = None
    attacks: list = field(default_factory=list)
    status: str = ""
    source: str | None = None

    def clear_stay(self) -> None:
        for name in ("lastMoveUsed", "moveThisTurn", "moveThisTurnResult", "moveLastTurnResult", "hurtAt"):
            self.fields.pop(name, None)
        self.readings.clear()
        self.attacks.clear()

    def health(self, text: str, change: int) -> int | None:
        hp = _hp(text)
        if hp is None:
            return None
        self.regenerator_exit.clear()  # A new public reading supersedes the silent switch-out heal.
        self.readings.append([*hp, change])
        return len(self.readings) - 1

    def snapshot(self, seen_status: str | None) -> dict:
        data = dict(self.fields, usedMoves=sorted(self.used))
        if self.attacks:
            data["attackedBy"] = self.attacks
        if self.attacks or "hurtAt" in data:
            data["hpReadings"] = self.readings
        if self.source and self.status == seen_status:
            data["statusSource"] = self.source
        return data

    def restore_target(self, history: dict, moves: list, order: dict) -> None:
        _, executed = self.last_order
        selected = dex.to_id(order.get("move_id"))
        target = order.get("target")
        if selected == executed or (selected and self.encore_slots):
            if target in (-2, -1, 1, 2):
                _set_targets(history, [target])
            elif self.encore_slots and selected != executed:
                _set_targets(history, self.encore_slots.original_targets(selected, automatic=True))
        elif self.encore_slots:
            # The opposing order is private. It may have selected the same move
            # (public target evidence still applies), or a different move entirely.
            locs = []
            if self.encore_slots.could_be_queued(executed):
                locs.extend(history.get("possibleTargetLocs", []))
                if "lastMoveTargetLoc" in history:
                    locs.append(history["lastMoveTargetLoc"])
            for move in moves or [""]:
                if dex.to_id(move) != executed and self.encore_slots.could_be_queued(move):
                    locs.extend(self.encore_slots.original_targets(move))
            if locs:
                _set_targets(history, locs)


@dataclass
class _Action:
    ident: str
    move: str
    target: str
    data: dict
    instructed: bool = False
    hits: dict = field(default_factory=dict)
    damage_hits: Counter = field(default_factory=Counter)
    success: bool = False
    failed: bool = False
    contact_ko: bool = False
    reflected_from: _Action | None = None


class BattleHistory:
    def __init__(self) -> None:
        self.mons: dict[str, _Mon] = {}
        self.slots: dict[str, str] = {}
        self.fainted: set[str] = set()
        self.empty_at_turn_start: set[str] = set()
        self.starting_slots: dict[str, str] = {}
        self.turn = 0
        self.faints: Counter = Counter()
        self.recent_faints: dict[tuple[str, int], str] = {}
        self.action: _Action | None = None
        self.last_move: dict | None = None
        self.last_success: str | None = None
        self.chewing: str | None = None

    def mon(self, key: str) -> _Mon:
        if key not in self.mons:
            self.mons[key] = _Mon()
        return self.mons[key]

    def _next_turn(self, turn: int) -> None:
        if not self.turn and turn > 1:
            for side in ("p1", "p2"):
                if (side, 0) in self.recent_faints:
                    self.recent_faints[side, turn - 1] = self.recent_faints.pop((side, 0))
            for mon in self.mons.values():
                if mon.last_order and mon.last_order[0] == 0:
                    mon.last_order = (turn - 1, mon.last_order[1])
        active = set(self.slots.values())
        for key in active:
            mon = self.mons[key]
            fields = mon.fields
            if "moveThisTurnResult" in fields:
                fields["moveLastTurnResult"] = fields.pop("moveThisTurnResult")
            else:
                fields.pop("moveLastTurnResult", None)
            fields.pop("moveThisTurn", None)
            fields["newlySwitched"] = False
            if turn != 1:
                for name in ("hurtAt", "usedItemThisTurn", "statsRaisedThisTurn", "statsLoweredThisTurn"):
                    fields.pop(name, None)
            mon.attacks = [a for a in mon.attacks if a["source"] in active and a["source"] not in self.fainted]
            for a in mon.attacks:
                a["thisTurn"] = False
        self.turn = turn
        self.empty_at_turn_start = {slot for slot, key in self.slots.items() if key in self.fainted}
        self.starting_slots = {key: slot for slot, key in self.slots.items() if key not in self.fainted}
        self.last_success = None

    def _switch(self, ident: str, hp: str) -> None:
        slot = _slot(ident)
        old = self.slots.get(slot)
        if old:
            leaves = self.mons[old]
            if old not in self.fainted:
                leaves.clear_stay()
                leaves.fields["newlySwitched"] = True
            leaves.fields.update(usedItemThisTurn=False, statsRaisedThisTurn=False, statsLoweredThisTurn=False)
        key = team_key(ident)
        self.slots[slot] = key
        self.fainted.discard(key)
        enters = self.mon(key)
        enters.used.clear()
        enters.fields["previouslySwitchedIn"] = enters.fields.get("previouslySwitchedIn", 0) + 1
        enters.fields["newlySwitched"] = True
        enters.health(hp, 0)

    def _result(self, result: bool | None) -> None:
        act = self.action
        act.success |= result is True
        act.failed |= result is False
        outcome = True if act.success else False if act.failed else None
        self.mon(team_key(act.ident)).fields["moveThisTurnResult"] = outcome
        if not act.reflected_from:
            self.last_success = act.move if outcome else None

    def _magic_bounce(self, previous: _Action, args: list[str]) -> None:
        """A bounced hit fails for its user even when the reflector's copy succeeds."""
        reflected = self.action
        # Several targets of the same spread move can reflect it independently.
        original = previous.reflected_from or previous
        if original.move != reflected.move or original.ident == reflected.ident:
            return
        reflected.reflected_from = original
        # Showdown appends the hit slots of each spread cast to the latest move line,
        # first for the reflection, then for any remaining targets of the original.
        spread = [a.removeprefix("[spread] ") for a in args if a.startswith("[spread] ")]
        hits_reflectors_side = (spread and original.data.get("target") == "allAdjacentFoes"
                                and any(slot.startswith(reflected.ident[:2]) for slot in spread[-1].split(",")))
        if len(spread) > 1 or hits_reflectors_side:
            original.success |= bool(spread.pop())
        original.failed = True
        self.mon(team_key(original.ident)).fields["moveThisTurnResult"] = original.success
        self.last_success = original.move if original.success else None
        if spread and spread[0]:
            self._result(True)

    def _reflected_event(self, tag: str, ident: str, value: str, args: list[str]) -> None:
        act = self.action
        original = act.reflected_from
        if act.data.get("target") == "allAdjacentFoes":
            # Once the original resumes, both its remaining hits and its misses belong to its user.
            other_foe = _slot(ident) and ident[:2] == act.ident[:2] and ident != act.ident
            original_missed = ident == original.ident and (tag == "-miss" or (tag == "-fail" and not value))
            if other_foe or original_missed:
                self.action = original
                return
        source = "move: " + act.data.get("name", "")
        if ((tag in ("-ability", "-start", "-enditem") and "[from] " + source in args)
                or (tag == "-endability" and act.move == "gastroacid")
                or (tag == "-activate" and value in ("trapped", source))):
            self._result(True)
        elif tag in ("-boost", "-unboost") and args == ["0"]:
            self._result(False)

    def _attack(self, ident: str, after: int | None = None) -> None:
        """Showdown records one attacker per move/target, with the last hit's damage."""
        act = self.action
        if ident == act.ident or not _slot(ident):
            return
        target = self.mon(team_key(ident))
        if ident not in act.hits:
            hit = {"source": team_key(act.ident), "slot": _slot(act.ident)[-1], "move": act.move, "thisTurn": True}
            target.attacks.append(hit)
            act.hits[ident] = hit
        if after is not None:
            act.hits[ident]["after"] = after
            act.damage_hits[ident] += 1
            target.fields["timesAttacked"] = target.fields.get("timesAttacked", 0) + 1

    def _health_event(self, tag: str, ident: str, value: str, args: list[str]) -> None:
        mon = self.mon(team_key(ident))
        damage = tag == "-damage"
        after = mon.health(value, -1 if damage else 1)
        if after is None:
            return
        act = self.action
        hp_cost = act and act.ident == ident and (
            (act.move in SELF_HP_COST and not any(a.startswith("[from]") for a in args))
            or (act.move == "struggle" and "[from] recoil" in args)
        )
        if damage and not hp_cost:
            mon.fields["hurtAt"] = after
        if (damage and act and ident == act.ident and mon.readings[after][0] == 0
                and CONTACT_DAMAGE.intersection(args)
                and any(a.startswith("[of] ") and (a[5:] == act.target or a[5:] in act.hits) for a in args)):
            act.contact_ko = True
            self._result(True)
        if self.action and not any(a.startswith("[from]") for a in args):
            self._result(True)
            if damage:
                self._attack(ident, after)
            elif self.action.data.get("category") == "Status":
                self._attack(ident)

    def _status_source(self, ident: str, args: list[str]) -> str | None:
        for arg in args:
            if arg.startswith("[of] ") and _slot(arg[5:]):
                return team_key(arg[5:])
        if any(a.startswith("[from] item:") or a == "[from] move: Rest" for a in args):
            return team_key(ident)
        act = self.action
        if act and (ident == act.target or ident in act.hits or act.ident == ident and act.move == "rest"):
            if not any(a.startswith("[from]") for a in args) or "[from] move: " + act.data.get("name", "") in args:
                return team_key(act.ident)
        return None

    def _record_target(self, mon: _Mon, act: _Action, *, draws_moves: bool = False,
                       ability_redirect: bool = False, tracks_target: bool = False, fresh_encore: bool = False,
                       regular_queue: bool = False) -> None:
        """Separate the selected slot from the final recipient printed by Showdown."""
        own = _slot(act.ident)
        foe = "p2" if own[:2] == "p1" else "p1"
        foe_slots = [i for i, letter in enumerate("ab", 1) if foe + letter not in self.empty_at_turn_start]
        kind = act.data.get("target")
        target = _slot(act.target)
        own_loc = -("ab".index(own[-1]) + 1)
        partner = "b" if own[-1] == "a" else "a"
        partner_loc = -("ab".index(partner) + 1)
        locs = []
        if kind in AUTO_FOE_TARGET:
            locs = foe_slots or [1]
        elif kind in ("self", "all", "allySide", "allyTeam"):
            locs = [own_loc]
        else:
            if target:
                loc = "ab".index(target[-1]) + 1
                locs = [loc if target.startswith(foe) else -loc]
            if kind in ("normal", "any", "adjacentFoe") and (draws_moves or ability_redirect or not target):
                # Follow Me can also draw a normal move aimed at the attacker's partner.
                options = foe_slots.copy()
                if kind != "adjacentFoe" and own[:2] + partner not in self.empty_at_turn_start:
                    options.append(partner_loc)
                # Lightning Rod and Storm Drain emit -activate only if the recipient changed.
                locs = [i for i in options if i not in locs] if ability_redirect else options
            elif target.startswith(foe) and kind in ("normal", "any", "adjacentFoe"):
                # The original foe could have fainted after orders were submitted.
                locs.extend(i for i in foe_slots if self.slots.get(foe + "ab"[i - 1]) in self.fainted)
                if act.data.get("smartTarget"):
                    locs.extend(foe_slots)
                elif tracks_target or act.data.get("tracksTarget"):
                    original = self.starting_slots.get(team_key(act.target))
                    if original:
                        locs.append("ab".index(original[-1]) + 1)
            elif kind == "adjacentAllyOrSelf" and target == own and self.slots.get(own[:2] + partner) in self.fainted:
                if own[:2] + partner not in self.empty_at_turn_start:
                    locs.append(partner_loc)
        _set_targets(mon.fields, locs)
        if fresh_encore:
            partner_slots = [] if own[:2] + partner in self.empty_at_turn_start else [partner_loc]
            mon.encore_slots = _EncoreSlots(own_loc, partner_slots, foe_slots, regular_queue)

    def record(self, tag: str, parts: list[str], *, draws_moves: bool = False, tracks_target: bool = False,
               move_type: str | None = None, fresh_encore: bool = False, regular_queue: bool = False,
               instructed: bool = False) -> None:
        ident = parts[2] if len(parts) > 2 else ""
        value = parts[3] if len(parts) > 3 else ""
        args = parts[4:]
        previous = self.action
        chewing = self.chewing
        self.chewing = None
        if tag in ("", "turn", "upkeep", "move", "cant", "switch", "drag"):
            # A successful Wish has no separate start message. Its failure is explicit.
            if self.action and self.action.move == "wish" and not self.action.failed:
                self._result(True)
            self.action = None
        if tag == "turn":
            if ident.isdecimal():
                self._next_turn(int(ident))
            return
        if tag == "-cureteam":
            for key, mon in self.mons.items():
                if key[:2] == ident[:2]:
                    mon.status, mon.source = "", None
            return
        if tag == "swap" and _slot(ident) and value in ("0", "1"):
            left, right = _slot(ident), ident[:2] + "ab"[int(value)]
            if left in self.slots and right in self.slots:
                self.slots[left], self.slots[right] = self.slots[right], self.slots[left]
            return
        if self.action and self.action.reflected_from:
            self._reflected_event(tag, ident, value, args)
        act = self.action
        if act and tag in ("-fieldstart", "-fieldend", "-sidestart", "-sideend", "-nothing"):
            self._result(True)
        if not _slot(ident):
            return
        key = team_key(ident)
        mon = self.mon(key)
        # A reconnect can start in the middle of a turn without the original switch events.
        if tag not in ("switch", "drag"):
            self.slots[_slot(ident)] = key
        if tag == "move" and args and _slot(args[0]):
            target_key = team_key(args[0])
            self.slots[_slot(args[0])] = target_key
            self.mon(target_key)
        if tag in ("switch", "drag") and args:
            self._switch(ident, args[0])
        elif tag == "move":
            move = dex.to_id(value)
            target = args[0] if args else ""
            self.action = _Action(ident, move, target, dex.move(move) or {}, instructed=instructed)
            # Copycat and Conversion 2 remember the move actually executed, including a called move.
            self.last_move = {"id": move}
            if move_type and move_type != self.action.data.get("type"):
                self.last_move["type"] = move_type
            mon.fields["lastMoveUsed"] = self.last_move
            self.last_success = None
            called = any(a.startswith(("[from] move:", "[from] ability:")) for a in args)
            if "[from] ability: Magic Bounce" in args:
                mon.fields.pop("moveThisTurnResult", None)
                if previous:
                    self._magic_bounce(previous, args)
            if not called:
                mon.fields["moveThisTurn"] = move
                mon.fields.pop("moveThisTurnResult", None)
                if not instructed:
                    # Instruct repeats the previously stored slot, even if its hit is redirected.
                    mon.last_order = (self.turn, move)
                    mon.encore_slots = None
                    self._record_target(mon, self.action, draws_moves=draws_moves, tracks_target=tracks_target,
                                        fresh_encore=fresh_encore, regular_queue=regular_queue)
                if move != "struggle" and "[from] lockedmove" not in args:
                    mon.used.add(move)
        elif tag == "cant":
            if value in ("flinch", "par", "slp", "frz", "nopp", "taunt", "Disable"):
                mon.fields["moveThisTurnResult"] = False
            elif value in ("recharge", "ability: Truant"):
                mon.fields["moveThisTurnResult"] = None
        elif tag in ("-damage", "-heal"):
            self._health_event(tag, ident, value, args)
        elif tag == "-sethp":
            mon.health(value, 0)
            if len(args) >= 2 and _slot(args[0]):
                self.mon(team_key(args[0])).health(args[1], 0)
            if act:
                self._result(True)
        elif tag == "faint":
            self.recent_faints[key[:2], self.turn] = key
            self.faints[key[:2]] += 1
            hit = act.hits.get(ident) if act else None
            readings = mon.readings
            mon.readings = []
            mon.clear_stay()
            if act and act.ident == ident and act.contact_ko:
                # faintMessages clears the user during the hit. useMove then writes its result back.
                mon.fields["moveThisTurnResult"] = True
            # faintMessages clears the old records before gotAttacked appends the KO hit.
            if hit and "after" in hit and readings[hit["after"]][0] == 0:
                mon.readings = readings
                mon.attacks.append(hit)
            mon.fields["newlySwitched"] = True
            self.slots[_slot(ident)] = key
            self.fainted.add(key)
            mon.source = None
        elif tag == "-enditem":
            # A popped Air Balloon leaves the previous recyclable item and its usage flag intact.
            item = dex.to_id(value)
            if chewing == ident and "[eat]" in args:
                mon.fields["ateBerry"] = True
            elif ("[eat]" in args or "[from] gem" in args or "[from] move: Fling" in args
                    or (item != "airballoon" and not any(a.startswith("[from]") for a in args))):
                mon.fields.update(lastItem=item, usedItemThisTurn=True)
                if "[eat]" in args:
                    mon.fields["ateBerry"] = True
            elif "[from] stealeat" in args:
                eater = next((a[5:] for a in args if a.startswith("[of] ") and _slot(a[5:])), "")
                if eater:
                    self.mon(team_key(eater)).fields["ateBerry"] = True
        elif tag == "-item":
            if any(a in ("[from] move: Recycle", "[from] ability: Harvest") for a in args):
                mon.fields["lastItem"] = ""
                if act and act.move == "recycle":
                    self._result(True)
            elif "[from] ability: Pickup" in args:
                donors = [self.mons[k] for k in self.slots.values() if k != key and k not in self.fainted
                          and self.mons[k].fields.get("usedItemThisTurn")
                          and self.mons[k].fields.get("lastItem") == dex.to_id(value)]
                if len(donors) == 1:
                    donors[0].fields["lastItem"] = ""
        elif tag == "-activate" and value == "ability: Cud Chew":
            self.chewing = ident
        elif tag == "-status":
            mon.status, mon.source = value, self._status_source(ident, args)
            if act and mon.source == team_key(act.ident):
                self._result(True)
                if act.data.get("category") == "Status":
                    self._attack(ident)
        elif tag == "-curestatus":
            mon.status, mon.source = "", None
        elif tag in ("-boost", "-unboost") and args and args[0].isdecimal() and int(args[0]):
            mon.fields["statsRaisedThisTurn" if tag == "-boost" else "statsLoweredThisTurn"] = True
            if act and not any(a.startswith("[from]") for a in args):
                self._result(True)
                if act.data.get("category") == "Status":
                    self._attack(ident)
        elif act and tag in ("-singleturn", "-singlemove", "-start", "-prepare"):
            if not any(a.startswith("[from]") for a in args):
                self._result(True)
                if act.data.get("category") == "Status":
                    self._attack(ident)
        elif act and tag in ("-fail", "-miss", "-immune", "-notarget"):
            # These onHit callbacks return Showdown's NOT_FAIL even though they announce a failed heal.
            heal_no_effect = (tag == "-fail" and act.reflected_from is not None and (
                (value == "heal" and act.move in ("healpulse", "floralhealing"))
                or (act.move == "purify" and ident == act.ident and not value)))
            self._result(heal_no_effect)
        elif act and tag == "-hitcount" and value.isdecimal() and act.damage_hits[ident]:
            # A hit absorbed by a Substitute can precede a hit reaching the Pokémon.
            mon.fields["timesAttacked"] += max(0, int(value) - act.damage_hits[ident])
        elif act and tag == "-activate" and value.removeprefix("move: ") == "Substitute" and "[damage]" in args:
            self._result(True)
        elif act and tag == "-end" and value == "Substitute" and act.data.get("category") in ("Physical", "Special"):
            self._result(True)
        elif act and tag == "-activate" and value in ("move: Protect", "move: Wide Guard", "move: Quick Guard"):
            self._result(None)
        elif act and tag == "-activate" and value in ("ability: Lightning Rod", "ability: Storm Drain"):
            user = self.mon(team_key(act.ident))
            if not act.instructed and user.last_order == (self.turn, act.move) and ident == act.target:
                self._record_target(user, act, ability_redirect=True)

    def apply(self, state: dict, committed_moves: dict | None = None, orders_by_turn: dict | None = None) -> None:
        """Use stable platform team keys until both native teams have been constructed."""
        state["lastMove"] = self.last_move
        state["lastSuccessfulMoveThisTurn"] = self.last_success
        for side_index, side in enumerate(state["sides"]):
            prefix = side["mons"][0]["key"][:2]
            now = state["turn"] if self.turn else 0
            side["faintHistory"] = {
                "total": self.faints[prefix], "thisTurn": self.recent_faints.get((prefix, now)),
                "lastTurn": self.recent_faints.get((prefix, now - 1)),
            }
            for i, spec in enumerate(side["mons"]):
                mon = self.mons.get(spec["key"])
                if mon and spec.get("rosterSource") != "preview_guess":
                    history = spec["history"] = mon.snapshot(spec.get("status"))
                    if side_index == 1 and i >= 2 and not spec["fainted"] and mon.regenerator_exit:
                        hp, maximum, _ = mon.regenerator_exit[-1]
                        # A bench entry may already contain a newer public reading.
                        if maximum == 100 and 0 < hp < 100 and hp == round(100 * spec["hpFrac"]):
                            history["regeneratorExit"] = mon.regenerator_exit
                    flags = state.get("forceSwitch", {}).get("ours", [])
                    if (side_index == 0 and i < len(flags) and flags[i] and not spec["fainted"]
                            and self.action and team_key(self.action.ident) == spec["key"] and self.action.data.get("selfSwitch")):
                        # Teleport and Baton Pass can reach a switch request without another success message.
                        history["moveThisTurnResult"] = True
                        spec["switchMove"] = self.action.move
                        if not self.action.reflected_from:
                            state["lastSuccessfulMoveThisTurn"] = self.action.move
                    if mon.last_order and (side_index == 0 or mon.encore_slots):
                        order = {}
                        if side_index == 0:
                            turn, _ = mon.last_order
                            orders = (orders_by_turn or {}).get(turn, {})
                            if committed_moves is not None and (turn == state["turn"] or not self.turn):
                                orders = committed_moves
                            order = orders.get(spec["key"]) or orders.get(spec.get("species"), {})
                        mon.restore_target(history, spec.get("set", {}).get("moves", []), order)
                else:
                    spec.pop("history", None)
