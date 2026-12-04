"""Reconstruct a single player's protocol and settle the next decision in native Showdown."""

import json
import subprocess
from pathlib import Path

import pytest

from agent.pokemon import simsearch


@pytest.mark.skipif(not simsearch.available(), reason="Requires the starter's local simulator")
@pytest.mark.parametrize("scenario", [
    "counterattack", "assurance", "rage-fist", "heal-after-hit", "spread", "immune", "protected",
    "faint", "retaliate", "recycle", "belch", "reentry",
    "regenerator", "regenerator-partial", "regenerator-gas", "follow-me", "fainted-target",
    "hidden-follow-me", "hidden-fainted-target",
    "flinch-after-cant", "flinch-after-action", "flinch-confirmed-secondary", "copycat-blocked", "copycat-called",
    "conversion-weather", "conversion-pixilate", "contact-roughskin", "contact-ironbarbs",
    "contact-helmet", "contact-aftermath", "ko-recoil", "ko-lifeorb", "ko-incoming",
    "encore-change", "hidden-encore-change", "encore-auto", "encore-after-dancer", "encore-after-instruct", "entry-counters",
    "unburden-berry", "unburden-knockoff", "unburden-reentry", "unburden-recycle", "unburden-gas", "unburden-gas-after",
    "unburden-gastroacid", "unburden-ability-swap", "unburden-item-swap",
    "balloon-pop", "balloon-substitute", "balloon-fling", "balloon-after-berry",
    "bounce-encore", "bounce-taunt", "bounce-spikes", "bounce-leer-split", "bounce-leer-twice", "bounce-parting-shot",
    "bounce-heal-pulse", "bounce-block",
])
def test_native_history_and_continuation(scenario):
    script = Path(__file__).with_name("pokemon_history.cjs")

    def native(mode, board=None):
        result = subprocess.run(["node", str(script), scenario, mode], input=json.dumps(board),
                                text=True, capture_output=True, timeout=15)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout) if result.stdout else None

    checkpoint = native("observe")
    orders = {int(turn): moves for turn, moves in checkpoint["orders"].items()}
    board = simsearch.build_state(checkpoint["obs"], checkpoint["cards"], committed_moves=checkpoint["committed"],
                                  orders_by_turn=orders)
    assert board
    native("compare", board)


def test_a_protocol_suffix_ages_moves_and_distinguishes_hp_costs_and_residual_damage():
    history = simsearch.LogFacts().feed([
        "|move|p1a: Azumarill|Belly Drum|p1a: Azumarill", "|-damage|p1a: Azumarill|88/176",
        "|-boost|p1a: Azumarill|atk|6", "|move|p2a: Jolteon|Substitute|p2a: Jolteon",
        "|-start|p2a: Jolteon|Substitute", "|-damage|p2a: Jolteon|75/100",
        "|move|p1b: Eevee|Tackle|p2a: Jolteon", "|-activate|p2a: Jolteon|move: Substitute|[damage]",
    ]).history
    drum, sub = (history.mons[k] for k in ("p1: Azumarill", "p2: Jolteon"))
    assert "hurtAt" not in drum.fields and "hurtAt" not in sub.fields and not sub.attacks
    history.record("-damage", "|-damage|p1a: Azumarill|77/176|[from] brn".split("|"))
    assert drum.readings[drum.fields["hurtAt"]][0] == 77 and not drum.attacks
    history.record("turn", "|turn|4".split("|"))
    assert drum.fields["moveLastTurnResult"] and "moveThisTurn" not in drum.fields and "hurtAt" not in drum.fields
    assert history.mons["p1: Eevee"].fields["moveLastTurnResult"] is True


def test_revealing_illusion_and_swapping_slots_do_not_count_as_another_entry():
    facts = simsearch.LogFacts().feed([
        "|switch|p1a: Eevee|Eevee|100/100", "|switch|p1b: Shuckle|Shuckle|100/100",
        "|turn|1", "|move|p1a: Eevee|Tackle|p2b: Jolteon", "|-damage|p2b: Jolteon|90/100",
        "|replace|p1a: Zoroark|Zoroark|100/100", "|swap|p1a: Zoroark|1",
    ])
    assert "p1: Eevee" not in facts.history.mons
    actual = facts.history.mons["p1: Zoroark"]
    assert actual.fields["previouslySwitchedIn"] == 1 and actual.used == {"tackle"}
    assert facts.history.slots["p1b"] == "p1: Zoroark"
    hit, = facts.history.mons["p2: Jolteon"].attacks
    assert (hit["source"], hit["slot"]) == ("p1: Zoroark", "a")


def test_switch_and_drag_clear_personal_move_and_flinch_while_global_move_persists():
    for event in ("switch", "drag"):
        facts = simsearch.LogFacts().feed([
            "|switch|p1a: Eevee|Eevee|100/100", "|turn|1", "|move|p1a: Eevee|Tackle|p2a: Shuckle",
            "|turn|2", "|cant|p1a: Eevee|flinch",
        ])
        assert facts.history.mon("p1: Eevee").fields["lastMoveUsed"] == {"id": "tackle"}
        assert facts.flinched == {"p1: Eevee"}
        facts.feed([f"|{event}|p1a: Umbreon|Umbreon|100/100", "|upkeep", "|turn|3",
                    "|switch|p1a: Eevee|Eevee|100/100"])
        assert facts.history.last_move == {"id": "tackle"}
        assert "lastMoveUsed" not in facts.history.mon("p1: Eevee").fields
        assert not facts.flinched


def test_regenerator_only_advances_a_stale_public_bar_once():
    log = ["|switch|p2a: Amoonguss|Amoonguss|100/100", "|turn|1", "|-damage|p2a: Amoonguss|32/100",
           "|switch|p2a: Eevee|Eevee|100/100"]
    abilities = {"p2: Amoonguss": "regenerator"}

    def departure(events, percent):
        facts = simsearch.LogFacts(initial_abilities=abilities).feed(events)
        def spec(name):
            return {"key": name, "fainted": False, "hpFrac": percent / 100}
        sides = [{"mons": [spec("p1: Pikachu")]},
                 {"mons": [spec("p2: Eevee"), spec("p2: Jolteon"), spec("p2: Amoonguss")]}]
        facts.history.apply({"turn": 1, "sides": sides})
        return sides[1]["mons"][2]["history"].get("regeneratorExit")

    assert departure(log, 32)[-1] == [32, 100, -1]
    assert departure(log, 65) is None
    assert departure(log + ["|-heal|p2a: Amoonguss|65/100"], 65) is None
    reentry = log + ["|switch|p2a: Amoonguss|Amoonguss|65/100", "|drag|p2a: Eevee|Eevee|100/100"]
    assert departure(reentry, 65) == [[65, 100, 0]]
    assert departure(log[:-1] + ["|-start|p2a: Amoonguss|Gastro Acid", log[-1]], 32) is None
    assert departure(log[:-1] + ["|faint|p2a: Amoonguss", log[-1]], 32) is None


def test_original_target_uncertainty_uses_living_slots_and_powder_immunity():
    start = ["|switch|p1a: Rillaboom|Rillaboom|100/100", "|switch|p1b: Eevee|Eevee|100/100",
             "|switch|p2a: Clefairy|Clefairy|100/100", "|switch|p2b: Amoonguss|Amoonguss|100/100"]
    def targets(events):
        mon = simsearch.LogFacts().feed(start + events).history.mons["p1: Rillaboom"]
        return mon.fields.get("possibleTargetLocs", [mon.fields.get("lastMoveTargetLoc")])

    hit = "|move|p1a: Rillaboom|Wood Hammer|p2b: Amoonguss"
    assert targets(["|faint|p2a: Clefairy", "|turn|2", hit]) == [2]
    assert targets(["|turn|1", "|faint|p2a: Clefairy", hit]) == [1, 2]
    assert targets(["|turn|1", "|-singleturn|p2b: Amoonguss|move: Rage Powder", hit]) == [2]
    assert targets(["|turn|1", "|-terastallize|p1a: Rillaboom|Fire",
                    "|-singleturn|p2b: Amoonguss|move: Rage Powder", hit]) == [-2, 1, 2]
