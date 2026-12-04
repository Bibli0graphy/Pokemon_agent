"""Exercise Showdown's mid-turn switch requests using only the acting player's view."""

import json
import subprocess
from unittest.mock import Mock

import pytest

from agent.pokemon import simsearch
from agent.pokemon.policy import PokemonAgent


def pivot_observation():
    def team(side, species):
        return {f"{side}: {name}": {"species": name, "current_hp_fraction": 1, "active": i < 2}
                for i, name in enumerate(species)}

    ours = team("p2", ["Rillaboom", "Slowbro", "Quagsire", "Magikarp"])
    foes = team("p1", ["Incineroar", "Sylveon", "Psyduck"])
    moves = {"Rillaboom": ["U-turn"], "Slowbro": ["Psychic"], "Incineroar": ["Tackle", "Protect"],
             "Sylveon": ["Protect"]}
    cards = [{"species": mon["species"], "moves": moves.get(mon["species"], ["Splash"])}
             for mon in [*ours.values(), *foes.values()]]
    return {
        "turn": 4, "team": ours, "opponent_team": foes,
        "active_pokemon": list(ours.values())[:2], "opponent_active_pokemon": list(foes.values())[:2],
        "available_switches": [list(ours.values())[2:], []], "force_switch": [True, False],
        "protocol_log": [
            "|turn|3", "|move|p2b: Slowbro|Psychic|p1a: Incineroar", "|upkeep", "|turn|4",
            "|move|p1b: Sylveon|Protect|p1b: Sylveon", "|-singleturn|p1b: Sylveon|Protect",
            "|move|p2a: Rillaboom|U-turn|p1a: Incineroar",
        ],
    }, cards


def run_engine_assertions(data, script):
    if not simsearch.available():
        pytest.skip("Requires Node and the starter's local simulator")
    preamble = """
const assert = require('node:assert/strict');
const {build, clone, search} = require('./engine.js');
const state = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
"""
    subprocess.run(["node", "-e", preamble + script], cwd=simsearch.SIM_DIR,
                   input=json.dumps(data), text=True, check=True, timeout=15)


@pytest.mark.parametrize("pivot", [False, True])
def test_rollouts_share_public_hp_samples_for_active_and_benched_opponents(pivot):
    obs, cards = pivot_observation()
    if not pivot:
        obs.update(force_switch=[False, False], protocol_log=["|turn|4"])
    next(c for c in cards if c["species"] == "Incineroar")["evs"] = {"hp": 252}
    obs["opponent_team"]["p1: Incineroar"].update(current_hp=49, max_hp=100, current_hp_fraction=.49)
    obs["opponent_team"]["p1: Psyduck"].update(current_hp=99, max_hp=100, current_hp_fraction=.99)
    board = simsearch.build_state(obs, cards)
    assert any(not order.get("move") for order in board.get("pendingMoves", [])) == pivot
    run_engine_assertions(board, """
const {Battle} = require('@pkmn/sim');
const {prepareSearch} = require('./engine.js');
const prepared = prepareSearch(state, 600, {depth: 1, maxOurs: 2, maxTheirs: 1});
const [active, , bench] = prepared.opponentHPRanges;
assert.deepEqual(active, {min: 97, max: 98});
assert.deepEqual(bench, {min: 123, max: 124});
const samples = new Map();
const choose = Battle.prototype.makeChoices;
Battle.prototype.makeChoices = function(ours, theirs) {
  if (this.turn === state.turn && this.requestState === prepared.battle.requestState) {
    const visible = this.p2.activeRequest?.side?.pokemon;
    if (visible) assert.equal(visible[0].condition, this.p2.pokemon[0].getHealth().secret);
    if (!samples.has(ours)) samples.set(ours, []);
    samples.get(ours).push([this.p2.pokemon[0].hp, this.p2.pokemon[2].hp]);
  }
  return choose.call(this, ours, theirs);
};
const result = prepared.run(600);
assert.equal(result.failed, 0);
assert(samples.size >= 2);
const firstPair = [...samples.values()][0].slice(0, 2);
for (const draws of samples.values()) assert.deepEqual(draws.slice(0, 2), firstPair);
assert.deepEqual(firstPair.map(pair => pair[0]).sort(), [97, 98]);
assert.deepEqual(firstPair.map(pair => pair[1]).sort(), [123, 124]);
""")


def test_confirmed_flinch_survives_a_pivot_and_blocks_the_submitted_move_only_this_turn():
    obs, cards = pivot_observation()
    log = obs["protocol_log"]
    log[-1:-1] = ["|move|p1a: Incineroar|Fake Out|p2b: Slowbro", "|-damage|p2b: Slowbro|90/100"]
    order = {"slowbro": {"move_id": "psychic", "target": 2}}
    state = simsearch.build_state(obs, cards, committed_moves=order)
    assert state["pendingMoves"] == [{"side": 0, "slot": 1, "move": "psychic", "target": 2}]
    assert state["sides"][0]["mons"][1]["moveEffects"]["flinch"] == {"duration": 1}
    suffix = {**obs, "protocol_log": log[-3:]}
    partial = simsearch.build_state(suffix, cards, committed_moves=order)
    assert partial["sides"][0]["mons"][1]["moveEffects"]["flinch"] == {"duration": 1}
    run_engine_assertions(state, """
const b = build(state, 23), p = b.p1.active[1], start = b.log.length;
assert.equal(p.volatiles.flinch.duration, 1);
assert(b.choose('p1', 'switch 3, pass'));
assert(b.log.slice(start).includes('|cant|p1b: Slowbro|flinch'));
assert(!b.log.slice(start).some(line => line.startsWith('|move|p1b: Slowbro')));
assert(!p.volatiles.flinch);
b.makeChoices('move splash, move psychic 1', 'move tackle 1, move protect');
assert(b.log.slice(start).some(line => line.startsWith('|move|p1b: Slowbro|Psychic')));
b.destroy();
""")
    next(card for card in cards if card["species"] == "Slowbro")["item"] = "Covert Cloak"
    protected = simsearch.build_state(obs, cards, committed_moves=order)
    run_engine_assertions(protected, """
const b = build(state, 23), start = b.log.length;
assert(!b.p1.active[1].volatiles.flinch);
assert(b.choose('p1', 'switch 3, pass'));
assert(b.log.slice(start).some(line => line.startsWith('|move|p1b: Slowbro|Psychic')));
b.destroy();
""")


@pytest.mark.parametrize("pivot", [False, True])
@pytest.mark.parametrize("healed", [False, True])
def test_each_rollouts_public_damage_matches_its_own_hp_sample(pivot, healed):
    obs, cards = pivot_observation()
    next(c for c in cards if c["species"] == "Incineroar")["evs"] = {"hp": 252}
    next(c for c in cards if c["species"] == "Slowbro")["moves"] = ["Tackle"]
    obs["opponent_team"]["p1: Incineroar"].update(current_hp=49, max_hp=100, current_hp_fraction=.49)
    obs["protocol_log"] = [
        "|switch|p1a: Incineroar|Incineroar|100/100", "|switch|p2b: Slowbro|Slowbro|170/170",
        "|turn|4", "|move|p2b: Slowbro|Tackle|p1a: Incineroar", "|-damage|p1a: Incineroar|49/100",
    ]
    if healed:
        obs["protocol_log"].append("|-heal|p1a: Incineroar|100/100|[from] move: Wish")
        obs["opponent_team"]["p1: Incineroar"].update(current_hp=100, current_hp_fraction=1)
    if pivot:
        obs["protocol_log"].append("|move|p2a: Rillaboom|U-turn|p1b: Sylveon")
    else:
        obs.update(turn=5, force_switch=[False, False])
        obs["protocol_log"].extend(["|upkeep", "|turn|5"])
    board = simsearch.build_state(obs, cards)
    run_engine_assertions(board, """
const {Battle} = require('@pkmn/sim');
const {prepareSearch} = require('./engine.js');
const prep = prepareSearch(state, 500, {depth: 1, maxOurs: 2, maxTheirs: 1});
const maxhp = prep.battle.p2.active[0].maxhp, healed = state.sides[1].mons[0].hpFrac === 1;
assert.deepEqual(prep.opponentHPRanges[0], healed ? {min: maxhp, max: maxhp} : {min: 97, max: 98});
const draws = new Set(), choose = Battle.prototype.makeChoices;
Battle.prototype.makeChoices = function(...orders) {
  if (this.turn === state.turn && this.requestState === prep.battle.requestState) {
    const p = this.p2.active[0], hit = p.getLastDamagedBy(true);
    assert.equal(hit.source, this.p1.active[1]);
    const after = p.maxhp - hit.damageValue;
    assert.equal(p.hp, healed ? p.maxhp : after);
    assert.equal(hit.thisTurn, Boolean(state.pendingMoves));
    assert.equal(p.hurtThisTurn, state.pendingMoves ? after : null);
    draws.add(after);
  }
  return choose.apply(this, orders);
};
assert.equal(prep.run(500).failed, 0);
assert.deepEqual([...draws].sort(), [97, 98]);
""")


@pytest.mark.parametrize(("move", "damage", "ability", "item", "source", "after", "expected"), [
    ("Fake Out", "|-damage|p2b: Slowbro|90/100", "", "", "", [], True),
    ("Upper Hand", "|-damage|p2b: Slowbro|90/100", "", "", "", [], True),
    ("Rock Slide", "|-damage|p2b: Slowbro|90/100", "", "", "", [], False),
    ("Fake Out", "|-activate|p2b: Slowbro|Substitute|[damage]", "", "", "", [], False),
    ("Fake Out", "|-activate|p2b: Slowbro|move: Protect", "", "", "", [], False),
    ("Fake Out", "|-damage|p2b: Slowbro|90/100|[from] item: Life Orb", "", "", "", [], False),
    ("Fake Out", "|-damage|p2b: Slowbro|90/100", "innerfocus", "", "", [], False),
    ("Fake Out", "|-damage|p2b: Slowbro|90/100", "shielddust", "", "moldbreaker", [], True),
    ("Fake Out", "|-damage|p2b: Slowbro|90/100", "innerfocus", "abilityshield", "moldbreaker", [], False),
    ("Fake Out", "|-damage|p2b: Slowbro|90/100", "", "covertcloak", "", ["|-enditem|p2b: Slowbro|Covert Cloak"], False),
    ("Fake Out", "|-damage|p2b: Slowbro|90/100", "", "", "sheerforce", [], False),
    ("Fake Out", "|-damage|p2b: Slowbro|90/100", "", "", "", ["|cant|p2b: Slowbro|flinch"], True),
    ("Rock Slide", "|-damage|p2b: Slowbro|90/100", "", "", "", ["|cant|p2b: Slowbro|flinch"], True),
    ("Fake Out", "|-damage|p2b: Slowbro|90/100", "", "", "", ["|faint|p2b: Slowbro"], False),
    ("Fake Out", "|-damage|p2b: Slowbro|90/100", "", "", "", ["|upkeep", "|turn|3"], False),
])
def test_infer_only_guaranteed_flinches_from_the_hit(move, damage, ability, item, source, after, expected):
    facts = simsearch.LogFacts({"p2: Slowbro": item}, {"p1: Incineroar": source, "p2: Slowbro": ability})
    facts.feed(["|turn|2", f"|move|p1a: Incineroar|{move}|p2b: Slowbro", damage, *after])
    assert ("flinch" in facts.active_move_effects("p2: Slowbro", facts.completed_turns())) == expected


def test_policy_remembers_its_submitted_move_and_skips_search_for_a_single_reserve(tmp_path, monkeypatch):
    obs, cards = pivot_observation()
    obs["clock"] = {"decision_seconds_left": 40, "bank_seconds_left": 100}
    policy = PokemonAgent(cache_path=tmp_path / "cards.sqlite")
    engine = Mock(usable=True)
    monkeypatch.setattr(policy, "_sim", engine)
    regular = {"type": "doubles_turn", "slots": [
        {"slot": i, "options": [{"type": "move", "move_id": move, "targets": [1, 2]}]}
        for i, move in enumerate(("uturn", "psychic"))
    ]}
    engine.search.return_value = {"ranked": [{"slots": [
        {"slot": 0, "type": "move", "move_id": "uturn", "target": 1},
        {"slot": 1, "type": "move", "move_id": "psychic", "target": 2},
    ]}]}
    start = {**obs, "force_switch": [False, False], "protocol_log": ["|turn|4"]}
    policy._turn(regular, start, cards, {})

    switch = {"type": "doubles_turn", "slots": [
        {"slot": 0, "options": [{"type": "switch", "species": s} for s in ("Quagsire", "Magikarp")]},
        {"slot": 1, "options": [{"type": "pass"}]},
    ]}
    engine.search.return_value = {"ranked": [
        {"slots": [{"slot": 0, "type": "switch", "species": s}, {"slot": 1, "type": "pass"}],
         "samples": 3, "value": value} for s, value in (("Magikarp", 0.7), ("Quagsire", 0.4))
    ]}
    evaluation = {}
    assert policy._turn(switch, obs, cards, evaluation)["slot_0"]["species"] == "Magikarp"
    board, budget_ms = engine.search.call_args.args
    assert budget_ms == 3000
    assert board["pendingMoves"][0] == {"side": 0, "slot": 1, "move": "psychic", "target": 2}
    assert board["switchOptions"] == {0: ["quagsire", "magikarp"], 1: []}
    assert [c["samples"] for c in evaluation["switch_candidates"]] == [3, 3]

    engine.search.reset_mock()
    switch["slots"][0]["options"].pop()
    evaluation = {}
    plan = policy._turn(switch, obs, cards, evaluation)
    assert plan["slot_0"] == {"type": "switch", "species": "Quagsire"} and plan["slot_1"] == {"type": "pass"}
    assert evaluation["source"] == "only_legal_switch"
    engine.search.assert_not_called()
    policy.close()


def test_pivot_resumes_pending_orders_and_keeps_the_original_targets():
    obs, cards = pivot_observation()
    order = {"slowbro": {"type": "move", "move_id": "psychic", "target": 2}}
    board = simsearch.build_state(obs, cards, committed_moves=order)
    assert board["forceSwitch"] == {"ours": [True, False], "theirs": [False, False]}
    assert board["pendingMoves"] == [{"side": 0, "slot": 1, "move": "psychic", "target": 2},
                                     {"side": 1, "slot": 0}]
    assert board["sides"][0]["mons"][0]["switchMove"] == "uturn"
    run_engine_assertions(board, """
const sampled = build(state, 123);
const hidden = sampled.queue.list.find(a => a.choice === 'move' && a.pokemon.side.n === 1);
assert.equal(hidden.move.id, 'tackle'); // Protect would have gone before U-turn.
sampled.destroy();
const ranked = search(state, 650, {depth: 2}).ranked;
assert.deepEqual(ranked.map(c => c.slots[0].species).sort(), ['Magikarp', 'Quagsire']);
assert(ranked.every(c => c.samples > 0));

// Fix the hidden target for this replay and verify the attack follows the field position.
Object.assign(state.pendingMoves[1], {move: 'tackle', target: 1});
const base = build(state, 123);
const b = clone(base);
const from = b.log.length;
assert(b.sides[1].activeRequest.wait);
assert(b.sides[1].active[1].volatiles.protect);
assert(b.choose('p1', 'switch 3, pass'));
const lines = b.log.slice(from);
const entry = lines.findIndex(x => x.startsWith('|switch|p1a: Quagsire') && x.includes('[from] U-turn'));
const hit = lines.indexOf('|move|p2a: Incineroar|Tackle|p1a: Quagsire');
assert(entry >= 0 && entry < hit && hit < lines.indexOf('|upkeep'));
assert(lines.includes('|move|p1b: Slowbro|Psychic|p2b: Sylveon'));
assert(lines.some(x => x.includes('|-activate|p2b: Sylveon|move: Protect')));
assert.equal(lines.filter(x => x.startsWith('|move|')).length, 2);
assert.equal(lines.filter(x => x === '|upkeep').length, 1);
assert.equal(b.turn, 5);
b.destroy();
base.destroy();
""")


@pytest.mark.skipif(not simsearch.available(), reason="Requires the starter's local simulator")
def test_pivot_trace_keeps_the_loaded_battle_even_when_search_finds_no_plan():
    obs, cards = pivot_observation()
    order = {"slowbro": {"type": "move", "move_id": "psychic", "target": 2}}
    board = simsearch.build_state(obs, cards, committed_moves=order)
    board["rootOptions"] = {0: [], 1: [{"type": "pass"}]}
    calls = []
    engine = simsearch.Engine(record_call=calls.append)
    try:
        result = engine.search(board, 200)
        assert result["ranked"] == [] and result["rollouts"] == 0
        call, = calls
        assert call["status"] == "completed" and call["input"]["state"]["pendingMoves"] == board["pendingMoves"]
        root = call["battle"]
        assert root["requests"][0]["forceSwitch"] == [True, False] and root["requests"][1]["wait"]
        assert root["resampled_orders"] == [{"side": 1, "slot": 0}]
        assert root["state"]["sides"][1]["pokemon"][1]["volatiles"]["protect"]["duration"] == 1
        queue = {a["pokemon"]: a for a in root["state"]["queue"] if a["choice"] == "move"}
        assert queue["[Pokemon:p1b]"]["moveid"] == "psychic" and queue["[Pokemon:p1b]"]["targetLoc"] == 2
        assert queue["[Pokemon:p2a]"]["moveid"] == "tackle"

        board["turn"] += 1
        assert call["input"]["state"]["turn"] == root["state"]["turn"] == 4
        assert engine.search({"sides": []}, 200) is None
        failed = calls[1]
        assert failed["input"]["state"] == {"sides": []} and failed["battle"] is None
        assert failed["status"] == "error" and failed["error"]
    finally:
        engine.close()


def test_parting_shot_delays_the_opposing_ko_replacement_and_scores_the_legal_bench():
    obs, cards = pivot_observation()
    cards[0]["moves"] = ["Parting Shot"]
    knocked_out = obs["opponent_active_pokemon"][1]
    knocked_out.update(fainted=True, current_hp_fraction=0)
    obs["opponent_active_pokemon"][1] = None
    obs["protocol_log"] = [
        "|turn|4", "|move|p2b: Slowbro|Psychic|p1b: Sylveon", "|faint|p1b: Sylveon",
        "|cant|p1a: Incineroar|flinch", "|move|p2a: Rillaboom|Parting Shot|p1a: Incineroar",
    ]
    board = simsearch.build_state(obs, cards)
    assert board["pendingMoves"] == []
    assert board["forceSwitch"] == {"ours": [True, False], "theirs": [False, False]}
    run_engine_assertions(board, """
const b = build(state, 5);
const from = b.log.length;
assert(b.sides[1].activeRequest.wait);
assert(b.choose('p1', 'switch 3, pass'));
assert(b.log.slice(from).some(x => x.includes('[from] Parting Shot')));
assert.equal(b.log.slice(from).filter(x => x === '|upkeep').length, 1);
assert.equal(b.turn, 4);
assert(b.sides[0].activeRequest.wait);
assert.deepEqual(b.sides[1].activeRequest.forceSwitch, [false, true]);
assert(b.choose('p2', 'pass, switch 3'));
assert.equal(b.turn, 5);
assert.equal(b.log.slice(from).filter(x => x === '|upkeep').length, 1);
assert(!b.log.slice(from).some(x => x.startsWith('|move|')));
b.destroy();

state.switchOptions = [['quagsire', 'magikarp'], []];
const ranked = search(state, 500, {depth: 2}).ranked;
assert.deepEqual(ranked.map(c => c.slots[0].species).sort(), ['Magikarp', 'Quagsire']);
assert(ranked.every(c => c.samples > 0 && c.slots[1].type === 'pass'));
state.switchOptions[0] = ['magikarp'];
assert.deepEqual(search(state, 350, {depth: 2}).ranked.map(c => c.slots[0].species), ['Magikarp']);
""")
    # Reconnect after upkeep, when only the KO replacement remains.
    obs["force_switch"] = [False, False]
    obs["protocol_log"].extend(["|switch|p2a: Quagsire|Quagsire|100/100|[from] Parting Shot", "|upkeep"])
    obs["active_pokemon"][0] = obs["team"]["p2: Quagsire"]
    board = simsearch.build_state(obs, cards)
    assert "pendingMoves" not in board
    assert board["forceSwitch"] == {"ours": [False, False], "theirs": [False, True]}
    run_engine_assertions(board, """
const b = build(state, 7);
const from = b.log.length;
assert(b.choose('p2', 'pass, switch 3'));
assert.equal(b.turn, 5);
assert(!b.log.slice(from).includes('|upkeep'));
b.destroy();
""")


def test_double_faint_preserves_each_players_positions_after_both_active_lists_clear():
    obs, cards = pivot_observation()
    for field in ("active_pokemon", "opponent_active_pokemon"):
        for mon in obs[field]:
            mon.update(fainted=True, current_hp_fraction=0, active=False)
        obs[field] = [None, None]
    obs.update(force_switch=[True, True], protocol_log=[
        "|turn|4", "|faint|p1b: Incineroar", "|faint|p2a: Slowbro",
        "|faint|p2b: Rillaboom", "|faint|p1a: Sylveon", "|upkeep",
    ])
    board = simsearch.build_state(obs, cards)
    assert [[m["key"] for m in s["mons"][:2]] for s in board["sides"]] == [
        ["p2: Slowbro", "p2: Rillaboom"], ["p1: Sylveon", "p1: Incineroar"]]
    assert board["forceSwitch"] == {"ours": [True, True], "theirs": [True, True]}

    # A suffix identifies only the right slot. The left must not consume that same body first.
    obs["protocol_log"] = ["|faint|p2b: Rillaboom", "|faint|p1b: Incineroar", "|upkeep"]
    partial = simsearch.build_state(obs, cards)
    assert [[m["key"] for m in s["mons"]] for s in partial["sides"]] == [
        [m["key"] for m in s["mons"]] for s in board["sides"]]
    obs["protocol_log"] = ["|upkeep"]
    assert simsearch.build_state(obs, cards) is None


def test_an_empty_slot_uses_its_latest_occupant_after_changes_of_position():
    team = {f"p1: {name}": {"species": name, "current_hp_fraction": 0, "active": True}
            for name in ("Eevee", "Meowth", "Pikachu", "Zoroark")}
    facts = simsearch.LogFacts().feed([
        "|faint|p1a: Eevee", "|switch|p1a: Meowth|Meowth|100/100",
        "|replace|p1a: Zoroark|Zoroark|100/100", "|drag|p1b: Pikachu|Pikachu|100/100",
        "|swap|p1a: Zoroark|1|[from] move: Ally Switch",
    ])
    assert facts.position_keys(team, [None, None]) == ["p1: Pikachu", "p1: Zoroark"]


def test_two_empty_slots_share_the_remaining_reserve_in_search_and_rollouts():
    def mon(species, hp):
        return {"set": {"species": species, "moves": ["Tackle"]}, "hpFrac": hp, "fainted": not hp}
    data = {
        "turn": 5, "forceSwitch": {"ours": [True, True], "theirs": [True, True]},
        "sides": [
            {"mons": [mon("Eevee", 0), mon("Raichu", 0), mon("Basculegion", 0.67)]},
            {"mons": [mon("Pikachu", 0), mon("Slowbro", 0), mon("Indeedee-F", 1)]},
        ],
    }
    run_engine_assertions(data, """
const {jointCombos, policyChoice, joinChoice} = require('./engine.js');
const game = build(state, 41);
const legal = ['pass, switch 3', 'switch 3, pass'];
for (const side of [0, 1]) {
  assert.deepEqual(jointCombos(game, side, 6).map(joinChoice).sort(), legal);
  const sampled = [0.1, 0.9].map(r => joinChoice(policyChoice(game, side, () => r, 4)));
  assert.deepEqual(sampled.sort(), legal);
}
for (const ours of legal) for (const theirs of legal) {
  const b = clone(game);
  assert(b.choose('p1', ours));
  assert(b.choose('p2', theirs));
  assert.equal(b.turn, 6);
  b.destroy();
}
game.destroy();
const result = search(state, 500, {depth: 2});
assert.deepEqual(result.ranked.map(p => p.choice).sort(), legal);
assert.deepEqual(result.theirs.map(p => p.choice).sort(), legal);
assert(result.ranked.every(p => p.samples > 0));
const limited = {...state, rootOptions: {0: [{type: 'pass'}], 1: [{type: 'switch', species: 'basculegion'}]}};
assert.deepEqual(search(limited, 200, {depth: 1}).ranked.map(p => p.choice), ['pass, switch 3']);

state.sides[0].mons.push({set: {species: 'Gengar', moves: ['Tackle']}, hpFrac: 1});
const twoReserves = build(state, 41);
assert.deepEqual(jointCombos(twoReserves, 0, 6).map(joinChoice).sort(), ['switch 3, switch 4', 'switch 4, switch 3']);
twoReserves.destroy();
""")
