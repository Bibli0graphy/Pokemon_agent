"""Public evidence, distinct brought teams, and shared-action search across hidden reserves."""

import subprocess

import pytest

from agent.pokemon import bench, simsearch


def test_observed_leads_change_team_weights_and_a_wrong_lead_prediction_stays_possible():
    groups = [
        {"four": list("abcd"), "group_weight": 0.4, "rule_leads": list("ab"), "rule_weight": 0.4},
        {"four": list("abef"), "group_weight": 0.6, "rule_leads": list("ae"), "rule_weight": 0.6},
    ]
    known, available = set("ab"), set("cdef")
    assert bench.rank(known, available, known, set(), groups, 4)[0][0] == tuple("ef")
    ranked = bench.rank(known, available, known, set("ab"), groups, 4)
    assert ranked[0][0] == tuple("cd")
    assert 0 < dict(ranked)[tuple("ef")] < ranked[0][1]
    assert sum(w for _, w in ranked) == pytest.approx(1)
    assert len(ranked) == 3 and set.union(*(set(pair) for pair, _ in ranked)) == available
    # One more reveal is a hard condition, including after it faints or leaves the field.
    ranked = bench.rank(set("abe"), set("cdf"), set("abe"), set("ab"), groups, 4)
    assert ranked[0][0] == ("f",) and {p for p, _ in ranked} == {("c",), ("d",), ("f",)}
    assert bench.rank(set("abef"), set("cd"), set("abef"), set("ab"), groups, 4) == []


def test_partial_protocol_uses_public_sheet_drafted_form_and_original_leads():
    names = ["Pikachu", "Clefairy", "Urshifu", "Arcanine", "Cresselia", "Dondozo"]
    preview = {"opponent_roster": [{"species": n} for n in names]}
    facts = simsearch.LogFacts().feed(["|poke|p2|Pikachu, L50", "|start",
        "|switch|p2a: Sparky|Pikachu, L50|100/100", "|switch|p2b: Clefairy|Clefairy, L50|100/100",
        "|turn|1", "|switch|p2a: Cresselia|Cresselia, L50, F|100/100", "|turn|2"])
    assert facts.opening_slots == {"p2a": "p2: Sparky", "p2b": "p2: Clefairy"}
    confirmed = [{"key": "p2: " + key, "set": {"species": name}}
                 for key, name in [("Cresselia", "Cresselia"), ("Clefairy", "Clefairy"), ("Sparky", "Pikachu")]]
    cards = [{"species": n, "moves": ["Splash"]} for n in names if n != "Urshifu"]
    cards += [{"species": "Urshifu-Rapid-Strike", "moves": ["Splash"], "_owner": "ours"},
              {"species": "Urshifu-Rapid-Strike", "moves": ["Surging Strikes"], "_owner": "theirs"}]
    groups = [{"four": ["Pikachu", "Clefairy", "Cresselia", "Urshifu-Rapid-Strike"],
               "group_weight": 1, "rule_leads": ["Clefairy", "Pikachu"], "rule_weight": 1}]
    results = simsearch.opponent_benches(confirmed, facts, cards, preview, groups)
    assert [r["reserves"][0]["species"] for r in results] == ["urshifurapidstrike", "arcanine", "dondozo"]
    assert results[0]["reserves"][0]["set"]["moves"] == ["Surging Strikes"]
    assert sum(r["weight"] for r in results) == pytest.approx(1)


@pytest.mark.skipif(not simsearch.available(), reason="Requires the local Showdown simulator")
def test_one_shared_action_is_scored_against_the_weighted_native_outcomes():
    script = """
const assert = require('node:assert/strict');
const {build, evaluate, prepareSearch} = require('./engine');
const mon = (name, fainted = false, hidden = false) => ({
  set: {species: name, moves: ['Splash']}, species: name.toLowerCase(), hpFrac: fainted ? 0 : 1, fainted,
  rosterSource: hidden ? 'preview_guess' : 'observation',
});
const shedinja = mon('Shedinja', false, true), skarmory = mon('Skarmory', false, true);
const benches = [{weight: 0.65, reserves: [shedinja]}, {weight: 0.35, reserves: [skarmory]}];
const state = {seed: 15, turn: 3, opponentBenches: benches,
  sides: [{mons: [mon('Magikarp', true), mon('Pikachu'), mon('Psyduck')]},
    {conditions: {spikes: {layers: 3}}, mons: [mon('Kricketot', true), mon('Shuckle'), shedinja]}],
  forceSwitch: {ours: [true, false], theirs: [true, false]}};
const opts = {depth: 1, maxOurs: 1, maxTheirs: 1};
const expected = benches.map(({reserves}) => {
  const side = {...state.sides[1], mons: [...state.sides[1].mons.slice(0, 2), ...reserves]};
  const b = build({...state, sides: [state.sides[0], side]}, state.seed);
  b.makeChoices('switch 3, pass', 'switch 3, pass');
  assert.equal(b.p2.active[0].hp === 0, reserves[0] === shedinja);
  const value = evaluate(b);
  b.destroy();
  return value;
});
const prep = prepareSearch(state, 600, opts), before = JSON.stringify(prep.battle.toJSON());
const result = prep.run(600);
assert.equal(JSON.stringify(prep.battle.toJSON()), before);
assert.equal(result.ranked[0].choice, 'switch 3, pass');
assert.equal(result.failed, 0);
const worlds = result.opponentScenarios;
assert.deepEqual(worlds.map(s => s.replies[0].slots[0].species), ['Shedinja', 'Skarmory']);
assert(worlds.every(w => w.rollouts > 0));
assert.equal(result.ranked[0].samples, worlds[0].rollouts + worlds[1].rollouts);
assert(Math.abs(worlds[0].rollouts - (2 + 0.65 * (result.rollouts - 4))) < 2);
const weighted = worlds.reduce((sum, w, i) => sum + w.weight * (1 + w.rollouts * expected[i]) / (2 + w.rollouts), 0);
for (const key of ['mix', 'worst', 'value']) assert(Math.abs(result.ranked[0][key] - weighted) < 1e-8);
prep.battle.destroy();
"""
    subprocess.run(["node", "-e", script], cwd=simsearch.SIM_DIR, check=True, timeout=12)


@pytest.mark.skipif(not simsearch.available(), reason="Requires the local Showdown simulator")
def test_changing_the_bench_weights_can_change_the_selected_move():
    script = """
const assert = require('node:assert/strict');
const {search} = require('./engine');
const mon = (species, moves, hidden = false) => ({set: {species, moves}, species: species.toLowerCase(),
  hpFrac: 1, rosterSource: hidden ? 'preview_guess' : 'observation'});
const gyarados = mon('Gyarados', ['Splash'], true), swampert = mon('Swampert', ['Splash'], true);
const ours = {mons: [mon('Mewtwo', ['Thunderbolt', 'Energy Ball']), mon('Chansey', ['Splash'])]};
const spent = {...mon('Mienshao', ['Fake Out']), moveActions: 1}, partner = mon('Blissey', ['Splash']);
const rootOptions = [['thunderbolt', 'energyball'].map(move_id => ({type: 'move', move_id, targets: [1]})),
  [{type: 'move', move_id: 'splash'}]];
for (const [first, second, expected] of [[gyarados, swampert, 'thunderbolt'], [swampert, gyarados, 'energyball']]) {
  const state = {seed: 431, turn: 3, sides: [ours, {mons: [spent, partner, first]}], rootOptions,
    opponentBenches: [{weight: 0.8, reserves: [first]}, {weight: 0.2, reserves: [second]}]};
  const r = search(state, 700, {depth: 1, maxOurs: 2, maxTheirs: 1, finalists: 2});
  assert.equal(r.failed, 0);
  assert(r.opponentScenarios.every(s => s.rollouts > 0));
  assert.equal(r.ranked[0].slots[0].move_id, expected);
}
"""
    subprocess.run(["node", "-e", script], cwd=simsearch.SIM_DIR, check=True, timeout=12)
