"""Regression tests for Wish when a Showdown battle is rebuilt from a public log."""

import json
import subprocess

import pytest

from agent.pokemon import simsearch


def test_wish_expires_on_upkeep_even_without_a_heal_message():
    cast = "|move|p2b: Scream Tail|Wish|p2b: Scream Tail"
    facts = simsearch.LogFacts().feed(["|turn|4", cast, "|upkeep", "|turn|5"])
    pending = {"p2b": ("p2: Scream Tail", 4)}
    assert facts.wishes == pending

    # Neither a second attempt on the same turn nor one on the next turn refreshes the Wish.
    repeat = ["|move|p2b: Scream Tail|Wish||[still]", "|-fail|p2b: Scream Tail"]
    assert simsearch.LogFacts().feed(["|turn|4", cast, *repeat]).wishes == pending
    assert facts.feed(repeat).wishes == pending
    assert facts.feed(["|upkeep"]).wishes == {}
    assert facts.feed(["|turn|6", cast]).wishes == {"p2b": ("p2: Scream Tail", 6)}


def test_wishes_resolve_independently_on_their_field_positions():
    left = "|move|p1a: Clefairy|Wish|p1a: Clefairy"
    right = "|move|p1b: Scream Tail|Wish|p1b: Scream Tail"
    foe = "|move|p2a: Sylveon|Wish|p2a: Sylveon"
    facts = simsearch.LogFacts().feed(["|turn|6", left, right, foe, "|-fail|p2a: Sylveon"])
    facts.feed(["|upkeep", "|turn|7", "|switch|p1b: Blissey|Blissey|10/100"])
    assert facts.wishes == {"p1a": ("p1: Clefairy", 6), "p1b": ("p1: Scream Tail", 6)}
    facts.feed(["|-heal|p1b: Blissey|50/100|[from] move: Wish|[wisher] Scream Tail"])
    assert facts.wishes == {"p1a": ("p1: Clefairy", 6)}
    assert facts.feed(["|turn|8"]).wishes == {}


def test_wish_at_turn_256_survives_the_gen9_turn_counter_wrap():
    facts = simsearch.LogFacts().feed([
        "|turn|256", "|move|p1a: Clefairy|Wish|p1a: Clefairy", "|upkeep", "|turn|257", "|upkeep",
    ])
    assert facts.wishes == {"p1a": ("p1: Clefairy", 256)}


@pytest.mark.skipif(not simsearch.available(), reason="Requires Node and the starter's local simulator")
@pytest.mark.parametrize("caster_fainted", [False, True])
def test_rebuilt_wish_heals_the_replacement_using_the_benched_casters_hp(caster_fainted):
    def mon(name, hp=1.0):
        return {"species": name, "current_hp_fraction": hp}

    ours = {f"p2: {name}": mon(name) for name in ("Magikarp", "Scream Tail", "Blissey")}
    ours["p2: Blissey"] = mon("Blissey", 0.1)
    foes = {f"p1: {name}": mon(name) for name in ("Eevee", "Psyduck")}
    protocol = ["|turn|6", "|move|p2b: Scream Tail|Wish|p2b: Scream Tail"]
    if caster_fainted:
        ours["p2: Scream Tail"] = mon("Scream Tail", 0)
        protocol.append("|faint|p2b: Scream Tail")
    protocol.extend(["|upkeep", "|switch|p2b: Blissey|Blissey|10/100", "|turn|7"])
    obs = {
        "team": ours, "opponent_team": foes,
        "active_pokemon": [ours["p2: Magikarp"], ours["p2: Blissey"]],
        "opponent_active_pokemon": list(foes.values()), "available_switches": [[], []],
        "protocol_log": protocol,
    }
    cards = [{"species": name, "moves": ["Wish" if name in {"Blissey", "Scream Tail"} else "Splash"]}
             for name in ("Scream Tail", "Blissey", "Magikarp", "Eevee", "Psyduck")]
    board = simsearch.build_state(obs, cards)
    assert board is not None
    check = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const { build, clone } = require('./engine.js');
const state = JSON.parse(fs.readFileSync(0, 'utf8'));
const early = build({ ...state, turn: 6 }, 123);
const initialHP = early.sides[0].active[1].hp;
early.fieldEvent('Residual');
assert.equal(early.sides[0].active[1].hp, initialHP);
assert.ok(early.sides[0].slotConditions[1].wish);
early.destroy();

const base = build(state, 123);
const b = clone(base);
const side = b.sides[0];
const receiver = side.active[1];
const caster = side.pokemon.find(p => p.species.id === 'screamtail');
const before = receiver.hp;
assert.notEqual(receiver.maxhp, caster.maxhp);
assert.equal(side.slotConditions[1].wish.source, caster);
b.makeChoices('move 1, move 1', 'move 1, move 1');
assert.match(b.getDebugLog(), /\|-fail\|p1b: Blissey/);
assert.match(b.getDebugLog(), /\[from\] move: Wish\|\[wisher\] Scream Tail/);
assert.equal(receiver.hp - before, Math.floor(caster.maxhp / 2));
assert.equal(side.slotConditions[1].wish, undefined);
b.makeChoices('move 1, move 1', 'move 1, move 1');
assert.equal(side.slotConditions[1].wish.source, receiver);
b.destroy();
base.destroy();
"""
    subprocess.run(["node", "-e", check], cwd=simsearch.SIM_DIR, input=json.dumps(board),
                   text=True, check=True, timeout=10)
