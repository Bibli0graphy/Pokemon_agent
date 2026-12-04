"""Regressions for move legality, PP, and consecutive protection in live battle snapshots."""

import json
import subprocess

import pytest

from agent.pokemon import battle, lookahead, simsearch, threat


def observation(log, **fields):
    sets = [
        ("Gyarados", "Intimidate", "", ["Waterfall", "Taunt", "Protect", "Splash"]),
        ("Cresselia", "Levitate", "", ["Tackle", "Helping Hand", "Protect", "Splash"]),
        ("Magikarp", "Swift Swim", "", ["Splash"]),
        ("Whimsicott", "Prankster", "", ["Encore", "Disable", "Splash", "Protect"]),
        ("Slowbro", "Shell Armor", "", ["Taunt", "Splash"]),
    ]
    cards = [dict(species=s, ability=a, item=i, moves=m) for s, a, i, m in sets]
    mons = {s: dict(species=s, current_hp_fraction=1, item=i) for s, _, i, _ in sets}
    ours = {f"p1: {s}": mons[s] for s in ("Gyarados", "Cresselia", "Magikarp")}
    foes = {f"p2: {s}": mons[s] for s in ("Whimsicott", "Slowbro")}
    return {
        "team": ours, "opponent_team": foes, "active_pokemon": list(ours.values())[:2],
        "opponent_active_pokemon": list(foes.values()), "available_switches": [[mons["Magikarp"]]] * 2,
        "protocol_log": log, **fields,
    }, cards


def board(log, **fields):
    result = simsearch.build_state(*observation(log, **fields))
    assert result is not None
    return result


def node(script, data):
    if not simsearch.available():
        pytest.skip("Requires the starter's local simulator")
    preamble = """
const assert = require('node:assert/strict');
const {build, clone, startBattle, refreshRequest, jointCombos, search} = require('./engine.js');
const data = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const moves = (b, side, slot) => b.sides[side].activeRequest.active[slot].moves.filter(m => !m.disabled).map(m => m.id);
"""
    return subprocess.run(["node", "-e", preamble + script], cwd=simsearch.SIM_DIR,
                          input=json.dumps(data), text=True, check=True, stdout=subprocess.PIPE, timeout=12).stdout


def test_rebuilt_encore_and_taunt_match_uninterrupted_play_on_both_sides():
    saved = json.loads(node("""
const b = startBattle(data.sides[0].mons, data.sides[1].mons, 23);
b.makeChoices('move waterfall 2, move splash', 'move splash, move taunt 2');
b.makeChoices('move taunt 1, move tackle 2', 'move encore 1, move splash');
assert.equal(b.p1.active[0].lastMove.id, 'waterfall');
assert.equal(b.p1.active[0].volatiles.encore.move, 'waterfall');
assert.equal(b.p1.active[1].volatiles.taunt.duration, 2);
console.log(JSON.stringify({log: b.log, saved: JSON.stringify(b.toJSON())}));
b.destroy();
""", board([])))
    # Supply only the public protocol. The opponent has no private move menu in a live battle.
    obs, cards = observation(saved["log"])
    ours = simsearch.build_state(obs, cards)
    other = simsearch.build_state({**obs, "team": obs["opponent_team"], "opponent_team": obs["team"],
                                   "active_pokemon": obs["opponent_active_pokemon"],
                                   "opponent_active_pokemon": obs["active_pokemon"], "available_switches": [[], []]}, cards)
    node("""
const reference = clone(data.saved), base = build(data.ours, 42), copy = clone(base), opponent = build(data.other, 12);
assert.deepEqual(moves(opponent, 1, 0), ['waterfall']);
assert.deepEqual(moves(opponent, 1, 1), ['tackle']);
assert.deepEqual(moves(copy, 0, 0), ['waterfall']);
assert(!copy.p1.activeRequest.active[0].trapped);
for (let t = 3; t <= 5; t++) {
  for (const b of [base, copy]) {
    assert.equal(b.turn, t);
    for (const slot of [0, 1]) assert.deepEqual(moves(b, 0, slot), moves(reference, 0, slot));
    for (const [slot, id] of [[0, 'encore'], [1, 'taunt']]) {
      assert.equal(b.p1.active[slot].volatiles[id]?.duration, reference.p1.active[slot].volatiles[id]?.duration);
    }
  }
  if (t < 5) for (const b of [reference, base, copy]) b.makeChoices('move waterfall 2, move tackle 2', 'move splash, move splash');
}
assert(moves(copy, 0, 0).includes('taunt') && moves(copy, 0, 1).includes('protect'));
for (const b of [reference, base, copy, opponent]) b.destroy();
""", {"ours": ours, "other": other, "saved": saved["saved"]})


def test_protect_counter_uses_success_events_and_resets_on_failure_or_switch():
    success = ["|move|p1a: Gyarados|Protect|p1a: Gyarados", "|-singleturn|p1a: Gyarados|Protect"]
    log = ["|turn|2", *success, "|upkeep", "|turn|3", *success]
    mid = board(log)
    after = board([*log, "|upkeep", "|turn|4"])
    fail = ["|move|p1a: Gyarados|Protect||[still]", "|-fail|p1a: Gyarados", "|upkeep", "|turn|5"]
    reset = board([*log, "|upkeep", "|turn|4", *fail])
    node("""
for (const [state, counter, duration, shield] of [[data.mid, 9, 2, true], [data.after, 9, 1, false], [data.reset, 1, 0, false]]) {
  const base = build(state, 7), b = clone(base), p = b.p1.active[0];
  assert.equal(!!p.volatiles.protect, shield);
  assert.equal(p.volatiles.stall?.duration || 0, duration);
  let denominator = 1;
  b.randomChance = (n, d) => { assert.equal(n, 1); denominator = d; return true; };
  assert(b.runEvent('StallMove', p));
  assert.equal(denominator, counter);
  b.destroy(); base.destroy();
}
""", dict(mid=mid, after=after, reset=reset))
    reentry = board([*log, "|switch|p1a: Magikarp|Magikarp|100/100", "|turn|4",
                     "|switch|p1a: Gyarados|Gyarados|100/100"])
    mon = reentry["sides"][0]["mons"][0]
    assert mon["moveEffects"] == {} and mon["lastMove"] is None and mon["ppUsed"]["protect"] == 2


def test_disable_pp_exhaustion_and_early_encore_end():
    log = ["|turn|1", "|move|p1a: Gyarados|Waterfall|p2b: Slowbro", "|upkeep", "|turn|2",
           "|move|p2a: Whimsicott|Encore|p1a: Gyarados", "|-start|p1a: Gyarados|Encore"]
    clash = board([*log, "|-start|p1a: Gyarados|Disable|Waterfall", "|turn|3"])
    last_pp = board([*log, "|turn|3"], available_moves=[[{"id": "waterfall", "current_pp": 1}], []])
    node("""
const clash = build(data.clash, 22);
assert.deepEqual(moves(clash, 0, 0), ['struggle']);
assert.equal(clash.p1.active[0].volatiles.disable.duration, 3);
assert(!clash.p1.activeRequest.active[0].trapped);
const b = build(data.last_pp, 22);
assert.equal(b.p1.active[0].getMoveData('waterfall').pp, 1);
b.makeChoices('move waterfall 2, move splash', 'move splash, move splash');
assert.equal(b.p1.active[0].getMoveData('waterfall').pp, 0);
assert(!b.p1.active[0].volatiles.encore);
assert(!moves(b, 0, 0).includes('waterfall') && moves(b, 0, 0).includes('protect'));
b.destroy(); clash.destroy();
""", dict(clash=clash, last_pp=last_pp))


def test_late_encore_early_removal_and_reentry():
    log = ["|turn|6", "|move|p1a: Gyarados|Waterfall|p2b: Slowbro",
           "|move|p2a: Whimsicott|Encore|p1a: Gyarados", "|-start|p1a: Gyarados|Encore",
           "|upkeep", "|turn|7"]
    assert board(log)["sides"][0]["mons"][0]["moveEffects"]["encore"] == {"move": "waterfall", "duration": 3}
    assert not board([*log, "|-end|p1a: Gyarados|Encore"])["sides"][0]["mons"][0]["moveEffects"]
    node("""
const b = build(data, 123);
b.makeChoices('switch 3, move splash', 'move splash, move splash');
b.makeChoices('switch 3, move splash', 'move splash, move splash');
assert.equal(b.p1.active[0].species.id, 'gyarados');
assert(!b.p1.active[0].volatiles.encore && moves(b, 0, 0).includes('taunt'));
assert.equal(b.p1.active[0].getMoveData('waterfall').pp, 23);
b.destroy();
""", board(log))


def test_choice_lock_requires_an_actual_move_with_the_item():
    log = ["|turn|2", "|move|p1a: Gyarados|Waterfall|p2b: Slowbro", "|-item|p1a: Gyarados|Choice Scarf",
           "|turn|3", "|cant|p1a: Gyarados|flinch", "|turn|4"]

    def holder(events, item):
        obs, cards = observation(events)
        obs["team"]["p1: Gyarados"]["item"] = item
        return simsearch.build_state(obs, cards)["sides"][0]["mons"][0]

    assert holder(log, "choicescarf")["choiceLock"] is None
    log.append("|move|p1a: Gyarados|Taunt|p2b: Slowbro")
    assert holder(log, "choicescarf")["choiceLock"] == "taunt"
    assert holder([*log, "|move|p1a: Gyarados|Struggle|p2a: Whimsicott"], "choicescarf")["choiceLock"] == "taunt"
    assert holder([*log, "|-enditem|p1a: Gyarados|Choice Scarf"], None)["choiceLock"] is None


def test_heuristic_fallback_uses_public_encore_and_protect_results():
    log = ["|turn|1", "|move|p1a: Gyarados|Waterfall|p2b: Slowbro", "|turn|2",
           "|move|p1b: Cresselia|Protect|p1b: Cresselia", "|-singleturn|p1b: Cresselia|Protect",
           "|move|p2a: Whimsicott|Encore|p1a: Gyarados", "|-start|p1a: Gyarados|Encore", "|turn|3"]

    def other_view(lines):
        obs, cards = observation(lines)
        return battle.make_ctx({**obs, "team": obs["opponent_team"], "opponent_team": obs["team"],
                                "active_pokemon": obs["opponent_active_pokemon"],
                                "opponent_active_pokemon": obs["active_pokemon"]}, pool_cards=cards)

    ctx = other_view(log)
    assert {m.lower() for m in threat.attacking_moves(ctx.theirs[0])} == {"waterfall"}
    assert {a["move_id"].lower() for a, _ in lookahead.Lookahead(ctx)._foe_options(0)} == {"waterfall"}
    assert ctx.theirs[1].protect_chance(None, ours=False) == 1 / 3
    log.extend(["|move|p1b: Cresselia|Protect||[still]", "|-fail|p1b: Cresselia", "|upkeep", "|turn|4"])
    assert other_view(log).theirs[1].protect_chance(None, ours=False) == 1


def test_private_root_options_apply_before_pruning_and_only_on_this_request():
    state = board(["|turn|2"])
    state["rootOptions"] = [
        [{"type": "move", "move_id": "taunt", "targets": [2]}],
        [{"type": "move", "move_id": "splash", "targets": [0]}],
    ]
    template = {"slots": [{"slot": i, "options": opts} for i, opts in enumerate(state["rootOptions"])]}
    wrong_target = {"slots": [{"slot": 0, "type": "move", "move_id": "taunt", "target": 1},
                              {"slot": 1, "type": "move", "move_id": "splash", "target": 0}]}
    assert simsearch.to_action(wrong_target, template) is None
    node("""
const b = build(data, 4);
const combos = jointCombos(b, 0, 1, data.rootOptions);
assert.equal(combos.length, 1);
assert.equal(combos[0][0].id, 'taunt'); assert.equal(combos[0][0].target, 2);
assert.deepEqual(moves(b, 0, 1), ['splash']); assert(moves(b, 1, 0).includes('encore'));
const ranked = search(data, 350, {slotK: 1, maxOurs: 1, maxTheirs: 1, depth: 1}).ranked;
assert.equal(ranked.length, 1);
assert(ranked[0].samples > 0 && ranked[0].slots[0].target === 2);
b.makeChoices('move taunt 2, move splash', 'move splash, move splash');
assert(moves(b, 0, 0).includes('waterfall') && moves(b, 0, 1).includes('protect'));
b.destroy();
""", state)


def test_glaive_rush_uses_its_success_event_and_lasts_until_the_next_action():
    user = "p1a: Gyarados"
    move = f"|move|{user}|Glaive Rush|p2b: Slowbro"
    success = f"|-singlemove|{user}|Glaive Rush|[silent]"
    log = ["|turn|3", move, success, "|upkeep", "|turn|4", "|move|p2b: Slowbro|Splash|p2b: Slowbro"]
    def active(events):
        return "glaiverush" in board(events)["sides"][0]["mons"][0]["moveEffects"]

    assert not active([move, "|-miss|p1a: Gyarados|p2b: Slowbro"])
    assert active(log)
    for event in (f"|move|{user}|Splash|{user}", f"|cant|{user}|flinch", f"|faint|{user}",
                  f"|drag|{user}|Gyarados, L50|100/100", f"|switch|{user}|Gyarados, L50|100/100"):
        assert not active([*log, event])
    assert active([*log, move, success])
    node("""
const base = build(data, 27), b = clone(base);
const user = b.p1.active[0], foe = b.p2.active[1];
const hit = b.dex.getActiveMove('tackle');
hit.willCrit = false;
b.randomizer = n => n;
assert(user.volatiles.glaiverush);
assert.equal(b.runEvent('Accuracy', user, foe, hit, 65), true);
const doubled = b.actions.getDamage(foe, user, hit);
b.actions.runMove('splash', user, 0);
assert(!user.volatiles.glaiverush);
assert.equal(b.runEvent('Accuracy', user, foe, hit, 65), 65);
assert.equal(doubled, 2 * b.actions.getDamage(foe, user, hit));
base.destroy(); b.destroy();
""", board(log))


def test_spent_fake_out_is_pruned_only_when_a_joint_alternative_exists():
    state = board(["|turn|3"])
    for side in state["sides"]:
        for mon in side["mons"][:2]:
            mon["set"]["moves"] = ["Fake Out", "Splash"]
            mon["moveActions"] = 1
    node("""
const {policyChoice} = require('./engine.js');
const b = build(data, 11);
for (const side of [0, 1]) {
  const pairs = jointCombos(b, side, 6);
  assert(pairs.length && pairs.every(pair => pair.every(o => o.id !== 'fakeout')));
  for (const r of [0.01, 0.5, 0.999]) assert(policyChoice(b, side, () => r, 9).every(o => o.id !== 'fakeout'));
}
const opener = {type: 'move', move_id: 'fakeout', targets: [1, 2]};
const swap = {type: 'switch', species: 'Magikarp'};
const forced = jointCombos(b, 0, 6, [[opener], [opener]]);
assert(forced.length && forced.every(pair => pair.every(o => o.id === 'fakeout')));
const shared = jointCombos(b, 0, 6, [[opener, swap], [opener, swap]]);
assert(shared.some(pair => pair[0].kind === 'switch') && shared.some(pair => pair[1].kind === 'switch'));
assert(shared.every(pair => pair.filter(o => o.id === 'fakeout').length === 1));
const narrow = jointCombos(b, 0, 1, [[opener, swap], [opener, swap]]);
assert(narrow.length && narrow.every(pair => pair.filter(o => o.kind === 'switch').length === 1));
b.makeChoices('switch 3, move splash', 'move splash, move splash');
b.makeChoices('switch 3, move splash', 'move splash, move splash');
assert.equal(b.p1.active[0].activeMoveActions, 0);
const fresh = jointCombos(b, 0, 6);
assert(fresh.some(pair => pair[0].id === 'fakeout') && fresh.every(pair => pair[1].id !== 'fakeout'));
b.destroy();
""", state)


def test_partner_targets_in_search_and_rollouts_follow_the_moves_effect_on_an_ally():
    def mon(species, moves, hp=1):
        return {"set": {"species": species, "moves": moves}, "hpFrac": hp}

    state = {"sides": [
        {"mons": [mon("Amoonguss", ["Pollen Puff", "Spore", "Sludge Bomb", "Earthquake"]),
                  mon("Iron Hands", ["Close Combat", "Seismic Toss", "Helping Hand", "Splash"], 0.25)]},
        {"mons": [mon("Slowbro", ["Splash", "Tackle"]), mon("Porygon2", ["Splash"])]},
    ]}
    node("""
const {slotOptions, policyChoice} = require('./engine.js');
const b = build(data, 19);
const targets = (side, slot, id) => slotOptions(b, side, slot).filter(o => o.id === id).map(o => o.target);
assert.deepEqual(targets(0, 0, 'sludgebomb'), [1, 2]);
assert.deepEqual(targets(0, 0, 'spore'), [1, 2]);
assert.deepEqual(targets(0, 1, 'closecombat'), [1, 2]);
assert.deepEqual(targets(0, 1, 'seismictoss'), [1, 2]);
assert.deepEqual(targets(0, 0, 'earthquake'), [0]);
assert.deepEqual(targets(0, 1, 'helpinghand'), [-1]);
assert.deepEqual(targets(0, 0, 'pollenpuff'), [1, 2, -2]);
assert(targets(1, 0, 'tackle').includes(-2));
const safe = pair => pair.every(o => o.target >= 0 || ['helpinghand', 'pollenpuff'].includes(o.id));
const pairs = jointCombos(b, 0);
assert(pairs.length && pairs.every(safe));
for (const r of [0.01, 0.5, 0.999]) assert(safe(policyChoice(b, 0, () => r, 45)));
const ally = b.p1.active[1], hp = ally.hp;
b.makeChoices('move pollenpuff -2, move splash', 'move splash, move splash');
assert(ally.hp > hp);
b.destroy();
""", state)


def battler(species, moves, ability="", item="", hp=1):
    return {"set": {"species": species, "moves": moves, "ability": ability, "item": item}, "hpFrac": hp}


def test_sleep_counter_tracks_failed_attempts_and_survives_benching():
    key = "p1: Cresselia"
    start = "|-status|p1b: Cresselia|slp|[from] move: Spore"
    blocked = "|cant|p1b: Cresselia|slp"
    facts = simsearch.LogFacts().feed(["|turn|4", start])
    assert facts.sleep_time(key) == {"min": 2, "max": 4, "elapsed": 0}
    facts.feed([blocked, "|switch|p1b: Magikarp|Magikarp|100/100", "|upkeep", "|turn|5",
                "|switch|p1a: Cresselia|Cresselia|84/100 slp"])
    assert facts.sleep_time(key) == {"min": 1, "max": 3, "elapsed": 1}
    facts.feed([blocked, "|move|p1b: Cresselia|Sleep Talk|p1b: Cresselia", blocked])
    assert facts.sleep_time(key) == {"min": 1, "max": 1, "elapsed": 3}
    facts.feed(["|-curestatus|p1b: Cresselia|slp"])
    assert key not in facts.sleep
    facts.feed(["|-status|p1b: Cresselia|slp|[from] move: Rest", blocked])
    assert facts.sleep_time(key) == {"min": 2, "max": 2, "elapsed": 1}
    early = simsearch.LogFacts(initial_abilities={key: "earlybird"}).feed([start, blocked])
    assert early.sleep_time(key) == {"min": 1, "max": 2, "elapsed": 2}
    partial = simsearch.LogFacts().feed([blocked])
    assert partial.sleep_time(key) == {"min": 1, "max": 3, "elapsed": 1}


def test_sleep_is_sampled_on_every_rollout_of_the_same_search():
    obs, cards = observation(["|turn|4", "|-status|p1b: Cresselia|slp|[from] move: Spore",
                              "|turn|5", "|cant|p1b: Cresselia|slp", "|upkeep", "|turn|6"])
    obs["team"]["p1: Cresselia"]["status"] = "slp"
    state = simsearch.build_state(obs, cards, seed=73)
    assert state["sides"][0]["mons"][1]["sleepTime"] == {"min": 1, "max": 3, "elapsed": 1}
    node("""
const {Battle} = require('../../../node_modules/@pkmn/sim');
const makeChoices = Battle.prototype.makeChoices, values = new Set(), outcomes = new Set();
Battle.prototype.makeChoices = function (...choices) {
  const sleeper = this.p1?.active[1];
  if (this.turn !== 6 || sleeper?.status !== 'slp') return makeChoices.apply(this, choices);
  values.add(sleeper.statusState.time);
  const start = this.log.length;
  const result = makeChoices.apply(this, choices);
  for (const line of this.log.slice(start)) {
    if (line.startsWith('|cant|p1b: Cresselia|slp')) outcomes.add('sleep');
    if (line.startsWith('|-curestatus|p1b: Cresselia|slp')) outcomes.add('wake');
  }
  return result;
};
data.rootOptions = {0: [{type:'move', move_id:'waterfall', targets:[1]}],
                    1: [{type:'move', move_id:'helpinghand', targets:[-1]}]};
const result = search(data, 900, {depth:1, maxTheirs:1});
assert(result.rollouts > 5 && !result.failed);
assert.deepEqual([...values].sort(), [1, 2, 3]);
assert.deepEqual([...outcomes].sort(), ['sleep', 'wake']);
// A pivot with a hidden opposing order builds fresh battles instead of cloning the reviewed root.
values.clear(); outcomes.clear();
data.forceSwitch.ours[0] = true;
data.sides[0].mons[0].switchMove = 'uturn';
data.pendingMoves = [{side:0, slot:1, move:'tackle', target:1}, {side:1, slot:1}];
data.rootOptions = {0:[{type:'switch', species:'Magikarp'}], 1:[{type:'pass'}]};
const pivot = search(data, 900, {depth:1, maxTheirs:1});
assert(pivot.rollouts > 5 && !pivot.failed);
assert.deepEqual([...values].sort(), [1, 2, 3]);
assert.deepEqual([...outcomes].sort(), ['sleep', 'wake']);
""", state)


def test_existing_screen_checks_removal_order_and_becomes_available_after_expiry():
    state = {"sides": [
        {"conditions": {"reflect": 1}, "mons": [battler("Klefki", ["Reflect", "Light Screen"], "Prankster"),
                                              battler("Magikarp", ["Splash"])]},
        {"mons": [battler("Weavile", ["Brick Break", "Splash"]), battler("Slowbro", ["Splash"])]},
    ]}
    node("""
const {slotOptions, policyChoice} = require('./engine.js');
const reflect = b => slotOptions(b, 0, 0).find(o => o.id === 'reflect');
const b = build(data, 7);
assert(reflect(b).fails); // Faster Brick Break still has lower priority than Prankster Reflect.
assert(jointCombos(b, 0).every(c => c[0].id !== 'reflect'));
const forced = jointCombos(b, 0, 6, [[{type:'move', move_id:'reflect'}], [{type:'move', move_id:'splash'}]]);
assert(forced.length === 1 && forced[0][0].id === 'reflect');
assert(!slotOptions(b, 0, 0).find(o => o.id === 'lightscreen').fails);
for (const roll of [.01, .5, .99]) assert.notEqual(policyChoice(b, 0, () => roll, 9)[0].id, 'reflect');
b.makeChoices('move lightscreen, move splash', 'move splash, move splash');
assert(!b.p1.sideConditions.reflect && !reflect(b).fails);
b.destroy();
data.sides[0].mons[0].set.ability = 'Magician';
const early = build(data, 7);
assert(!reflect(early).fails);
early.makeChoices('move reflect, move splash', 'move brickbreak 1, move splash');
assert.equal(early.p1.sideConditions.reflect.duration, 4);
early.destroy();
data.trickRoom = 3;
const reversed = build(data, 7);
assert(reflect(reversed).fails);
reversed.destroy();
data.sides[1].mons.push({set:{species:'Mr. Rime', ability:'Screen Cleaner', moves:['Splash']}, hpFrac:1});
const switched = build(data, 7);
assert(!reflect(switched).fails);
switched.makeChoices('move reflect, move splash', 'switch 3, move splash');
assert.equal(switched.p1.sideConditions.reflect.duration, 4);
switched.destroy();
""", state)


def test_spore_distinguishes_a_sleeping_switch_in_from_a_possible_wake_up():
    state = {"sides": [
        {"mons": [battler("Amoonguss", ["Spore", "Sludge Bomb"]), battler("Magikarp", ["Splash"])]},
        {"mons": [battler("Whimsicott", ["Splash"]), battler("Rillaboom", ["Splash"]),
                  {**battler("Landorus-Therian", ["Splash"]), "status": "slp",
                   "sleepTime": {"min": 1, "max": 3, "elapsed": 1}}]},
    ]}
    node("""
const {slotOptions} = require('./engine.js');
const spore = b => slotOptions(b, 0, 0).find(o => o.id === 'spore' && o.target === 1);
const asleep = build(data, 11);
assert(spore(asleep).fails);
assert(jointCombos(asleep, 0).every(c => c[0].id !== 'spore'));
asleep.makeChoices('move spore 1, move splash', 'switch 3, move splash');
assert(!asleep.log.some(l => l.startsWith('|-status|p2a: Landorus') && l.includes('|slp')));
asleep.destroy();
const bench = data.sides[1].mons[2]; bench.status = null;
const awake = build(data, 11);
assert.equal(spore(awake).conditional.change.into.species.name, 'Landorus-Therian');
awake.makeChoices('move spore 1, move splash', 'switch 3, move splash');
assert(awake.log.some(l => l.startsWith('|-status|p2a: Landorus') && l.includes('|slp')));
awake.destroy();
data.sides[1].mons = [bench, data.sides[1].mons[1]]; bench.status = 'slp';
for (const seed of [1, 9, 21]) {
  const canWake = build(data, seed);
  assert(spore(canWake).conditional && !spore(canWake).fails);
  canWake.destroy();
}
bench.sleepTime = {min:1, max:1, elapsed:3};
const waking = build(data, 11), from = waking.log.length;
waking.makeChoices('move spore 1, move splash', 'move splash, move splash');
const lines = waking.log.slice(from);
const cure = lines.findIndex(l => l.startsWith('|-curestatus|p2a: Landorus') && l.includes('|slp'));
const sleep = lines.findIndex(l => l.startsWith('|-status|p2a: Landorus') && l.includes('|slp'));
assert(cure >= 0 && sleep > cure);
waking.destroy();
bench.sleepTime = {min:2, max:4, elapsed:0};
const fresh = build(data, 11);
assert(spore(fresh).fails);
fresh.destroy();
""", state)


def test_terrain_checks_both_targets_and_both_sides_again_after_upkeep():
    lead = battler("Lucario", ["Fake Out", "Bullet Punch", "Helping Hand", "Aura Sphere"])
    wing = battler("Tornadus", ["Splash"])
    node("""
const {slotOptions, policyChoice} = require('./engine.js');
const b = build(data, 23);
const legal = (side, id, target) => jointCombos(b, side, 2).some(pair => pair[0].id === id && pair[0].target === target);
const seed = b.prng.getSeed(), log = b.log.length;
for (const side of [0, 1]) {
  const menu = slotOptions(b, side, 0);
  for (const id of ['fakeout', 'bulletpunch']) {
    assert(menu.find(o => o.id === id && o.target === 1).fails);
    assert(!menu.find(o => o.id === id && o.target === 2).fails);
    assert(!legal(side, id, 1));
    for (const r of [0.01, 0.5, 0.99]) {
      const [pick] = policyChoice(b, side, () => r, 12);
      assert(pick.id !== id || pick.target !== 1);
    }
  }
  assert(legal(side, 'fakeout', 2));
  assert(menu.some(o => o.id === 'helpinghand' && o.target === -2 && !o.fails));
}
assert.deepEqual(b.prng.getSeed(), seed);
assert.equal(b.log.length, log);
const airborne = clone(b);
airborne.makeChoices('move fakeout 2, move splash', 'move bulletpunch 1, move splash');
assert(airborne.p2.active[1].hp < airborne.p2.active[1].maxhp);
assert(airborne.log.some(line => line.startsWith('|cant|p2b: Tornadus|flinch')));
airborne.destroy();
const grounded = b.p2.active[0], hp = grounded.hp;
b.makeChoices('move fakeout 1, move splash', 'move bulletpunch 1, move splash');
assert.equal(grounded.hp, hp);
assert(b.log.some(line => line.includes('move: Psychic Terrain')));
assert.equal(b.field.terrain, '');
for (const side of [0, 1]) {
  assert(!slotOptions(b, side, 0).find(o => o.id === 'bulletpunch' && o.target === 1).fails);
  assert(jointCombos(b, side).some(c => c[0].id === 'bulletpunch' && c[0].target === 1));
  const [nextPick] = policyChoice(b, side, () => 0, 9);
  assert.equal(nextPick.id, 'bulletpunch');
  assert.equal(nextPick.target, 1);
  assert(!legal(side, 'fakeout', 2));
}
b.destroy();
""", {"terrain": "psychicterrain", "terrainLeft": 1, "sides": [{"mons": [lead, wing]}] * 2})


def test_search_keeps_the_specific_switch_that_can_turn_an_immunity_into_a_hit():
    state = {"sides": [
        {"mons": [battler("Indeedee-F", ["Psychic", "Dazzling Gleam"]), battler("Chansey", ["Splash"])]},
        {"mons": [battler("Incineroar", ["Flare Blitz", "Darkest Lariat"]), battler("Umbreon", ["Splash"]),
                  battler("Chien-Pao", ["Splash"]), battler("Iron Hands", ["Splash"])]},
    ]}
    node("""
const {slotOptions} = require('./engine.js');
const b = build(data, 31);
const attack = slotOptions(b, 0, 0).find(o => o.id === 'psychic' && o.target === 1);
assert(!attack.fails);
assert.equal(attack.conditional.change.slot, 0);
assert.equal(attack.conditional.change.into.species.name, 'Iron Hands');
for (const choice of ['move darkestlariat 1', 'switch 3', 'switch 4']) {
  const branch = clone(b);
  branch.makeChoices('move psychic 1, move splash', choice + ', move splash');
  const target = branch.p2.active[0];
  assert.equal(target.hp < target.maxhp, choice === 'switch 4');
  branch.destroy();
}
data.rootOptions = [[{type: 'move', move_id: 'psychic', targets: [1]}], [{type: 'move', move_id: 'splash'}]];
const result = search(data, 360, {slotK: 1, foeK: 1, maxTheirs: 2, depth: 1});
assert(result.ranked[0].samples >= 2 && !result.failed);
assert(result.theirs.some(r => r.choice.startsWith('switch 4,')));
assert(result.theirs.some(r => !r.choice.includes('switch')));
assert(Math.abs(result.theirs.reduce((s, r) => s + r.w, 0) - 1) < 1e-9);
b.destroy();
""", state)


def test_opponent_switch_shortlist_keeps_a_partners_earthquake_next_to_levitate():
    state = {"seed": 77, "sides": [
        {"mons": [battler("Rhydon", ["Earthquake"]), battler("Aggron", ["Splash"])]},
        {"mons": [battler("Magnezone", ["Flash Cannon", "Thunderbolt", "Tri Attack", "Protect"]),
                  battler("Garchomp", ["Earthquake", "Dragon Claw", "Rock Slide", "Protect"]),
                  battler("Cresselia", ["Ice Beam"], "Levitate"), battler("Magikarp", ["Splash"], hp=0.08)]},
    ]}
    node("""
const {prepareSearch} = require('./engine.js');
const options = {maxTheirs: 6, depth: 1};
const old = search(data, -1, {...options, foeSwitchSlots: 0}).theirs;
const pair = 'switch 3, move 1';
assert(!old.some(r => r.choice === pair));
assert.deepEqual(search(data, -1, options).theirs, search(data, -1, {...options, foeSwitchSlots: 4}).theirs);
const prep = prepareSearch(data, -1, {...options, foeSwitchSlots: 2});
const before = JSON.stringify(prep.battle.toJSON());
const choices = prep.run(-1).theirs;
assert.equal(JSON.stringify(prep.battle.toJSON()), before);
assert.deepEqual(choices, prep.run(-1).theirs);
assert.deepEqual(prep.run(0).theirs, old);
assert(choices.some(r => r.choice === pair));
assert.equal(choices.length, 6);
assert.equal(choices.filter(r => r.choice.includes('switch')).length, 2);
// With two switches already present, improve their partners without taking another stay slot.
const menus = [0, 2].map(quota => search(data, -1, {maxTheirs: 10, foeSwitchSlots: quota}).theirs.map(r => r.choice));
assert(menus.every(menu => menu.filter(c => c.includes('switch')).length === 2));
assert.deepEqual(menus[0].filter(c => !c.includes('switch')), menus[1].filter(c => !c.includes('switch')));
assert(menus[1].includes(pair) && !menus[0].includes(pair));
const live = prep.run(1000);
assert.deepEqual(live.theirs, choices);
assert(live.rollouts > 0 && live.ranked.length && !live.failed);
const actual = clone(prep.battle);
actual.makeChoices('move earthquake, move splash', pair);
const target = actual.p2.active[0];
assert.equal(target.species.id, 'cresselia');
assert.equal(target.hp, target.maxhp);
assert(actual.p1.pokemon.some(p => p.hp < p.maxhp));
actual.destroy();
prep.battle.destroy();
""", state)


def test_opponent_switch_reservation_returns_unused_places_when_staying_wins():
    state = {"seed": 77, "sides": [
        {"mons": [battler("Gyarados", ["Splash"]), battler("Gastrodon", ["Splash"])]},
        {"mons": [battler("Jolteon", ["Thunderbolt", "Shadow Ball", "Protect"]),
                  battler("Venusaur", ["Leaf Storm", "Sludge Bomb", "Protect"]),
                  battler("Cresselia", ["Ice Beam"], "Levitate"), battler("Magikarp", ["Splash"])]},
    ]}
    node("""
const options = {maxTheirs: 8};
const old = search(data, -1, {...options, foeSwitchSlots: 0}).theirs;
const b = build(data, data.seed);
b.makeChoices('move splash, move splash', old[0].choice);
assert.equal(b.winner, 'them');
b.destroy();
assert(old.every(r => !r.choice.includes('switch')));
for (const quota of [2, 4, 6]) {
  assert.deepEqual(search(data, -1, {...options, foeSwitchSlots: quota}).theirs, old);
}
""", state)


def test_only_actionable_move_in_a_lone_endgame_and_forced_immune_move():
    state = {"sides": [
        {"mons": [battler("Kadabra", ["Splash"], hp=0), battler("Indeedee-F", ["Psychic", "Follow Me", "Dazzling Gleam"])]},
        {"mons": [battler("Incineroar", ["Splash"]), battler("Glaceon", ["Splash"], hp=0)]},
    ]}
    node("""
const {slotOptions, policyChoice} = require('./engine.js');
const b = build(data, 51);
const raw = () => slotOptions(b, 0, 1);
assert(raw().find(o => o.id === 'psychic').fails && raw().find(o => o.id === 'followme').fails);
assert(jointCombos(b, 0, 1).every(c => c[1].id === 'dazzlinggleam'));
for (const r of [0.001, 0.5, 0.999]) assert.equal(policyChoice(b, 0, () => r, 12)[1].id, 'dazzlinggleam');
const privateMenu = [[{type: 'pass'}], [{type: 'move', move_id: 'psychic', targets: [1]}]];
assert.equal(jointCombos(b, 0, 1, privateMenu)[0][1].id, 'psychic');
const result = search(data, 300, {depth: 1});
assert.deepEqual(result.ranked.map(r => r.slots[1].move_id), ['dazzlinggleam']);
const target = b.p2.active[0];
target.setItem('ringtarget');
assert(!raw().find(o => o.id === 'psychic').fails);
b.makeChoices('pass, move psychic 1', 'move splash, pass');
assert(target.hp < target.maxhp);
b.destroy();
""", state)


def test_switching_in_a_terrain_setter_can_enable_a_partners_priority_move():
    state = {"terrain": "psychicterrain", "terrainLeft": 3, "sides": [
        {"mons": [battler("Incineroar", ["Fake Out", "Tackle"]), battler("Chansey", ["Splash"]),
                  battler("Rillaboom", ["Splash"], "Grassy Surge")]},
        {"mons": [battler("Slowbro", ["Splash"]), battler("Blissey", ["Splash"])]},
    ]}
    node("""
const {slotOptions} = require('./engine.js');
const b = build(data, 55), base = clone(b);
const move = slotOptions(b, 0, 0).find(o => o.id === 'fakeout' && o.target === 1);
assert(!move.fails && move.conditional);
assert.equal(move.conditional.change.slot, 1);
assert.equal(move.conditional.change.into.species.name, 'Rillaboom');
assert(jointCombos(b, 0, 1).some(([a,c]) => a.str === move.str && c.species === 'Rillaboom'));
for (const [battle, ally, connects] of [[b, 'move splash', false], [base, 'switch 3', true]]) {
  const t = battle.p2.active[0], hp = t.hp;
  battle.makeChoices('move fakeout 1, ' + ally, 'move splash, move splash');
  assert.equal(t.hp < hp, connects);
  assert.equal(battle.field.terrain, connects ? 'grassyterrain' : 'psychicterrain');
  assert.equal(battle.log.some(line => line.startsWith('|cant|p2a: Slowbro|flinch')), connects);
  battle.destroy();
}
// Removing Psychic Terrain still cannot make a Normal move hit a Ghost.
data.sides[1].mons[0].set.species = 'Gengar';
const protectedTarget = build(data, 55);
assert(slotOptions(protectedTarget, 0, 0).find(o => o.id === 'fakeout' && o.target === 1).fails);
protectedTarget.makeChoices('move fakeout 1, switch 3', 'move splash, move splash');
assert.equal(protectedTarget.field.terrain, 'grassyterrain');
assert.equal(protectedTarget.p2.active[0].hp, protectedTarget.p2.active[0].maxhp);
protectedTarget.destroy();
""", state)


@pytest.mark.parametrize(("ability", "item"), [("Inner Focus", ""), ("", "Covert Cloak")])
def test_flinch_immunity_removes_the_flinch_bonus_and_keeps_damage(ability, item):
    state = {"sides": [
        {"mons": [battler("Incineroar", ["Fake Out", "First Impression"]), battler("Chansey", ["Splash"])]},
        {"mons": [battler("Dragonite", ["Splash"], ability, item), battler("Dragonite", ["Splash"])]},
    ]}
    node("""
const {slotOptions} = require('./engine.js');
const b = build(data, 18), target = b.p2.active[0], hp = target.hp;
const move = slotOptions(b, 0, 0).find(o => o.id === 'fakeout' && o.target === 1);
assert(!move.fails && !move.conditional);
// With one slot in the shortlist, only Fake Out against the flinchable opponent earns its full bonus.
const shortlist = jointCombos(b, 0, 1);
assert(shortlist.every(([o]) => o.id === 'fakeout' && o.target === 2));
b.makeChoices('move fakeout 1, move splash', 'move splash, move splash');
assert(target.hp < hp);
assert(b.log.some(line => line.startsWith('|move|p2a: Dragonite|Splash')));
b.destroy();
""", state)


def test_spread_damage_priority_modifiers_and_status_type_exceptions():
    state = {"terrain": "psychicterrain", "terrainLeft": 1, "sides": [
        {"mons": [battler("Whimsicott", ["Taunt", "Helping Hand", "Hyper Voice", "Expanding Force"], "Prankster"),
                  battler("Hypno", ["Hypnosis", "Splash"])]},
        {"mons": [battler("Sableye", ["Splash"]), battler("Tornadus", ["Splash"])]},
    ]}
    node("""
const {slotOptions} = require('./engine.js');
const b = build(data, 9);
const raw = (slot, id, t) => slotOptions(b, 0, slot).find(o => o.id === id && o.target === t);
assert(raw(0, 'taunt', 1).move.pranksterBoosted);
assert(raw(0, 'taunt', 1).fails);
assert(!raw(0, 'taunt', 2).fails && !raw(0, 'helpinghand', -2).fails);
assert(!raw(1, 'hypnosis', 1).blocked);
for (const m of ['hypervoice','expandingforce']) {
  const o = slotOptions(b, 0, 0).find(o => o.id === m);
  assert(!o.fails && !o.conditional);
  assert.deepEqual(o.blocked.map(p => p.species.name), ['Sableye']);
}
const a = b.p2.active[0], c = b.p2.active[1];
b.makeChoices('move expandingforce 1, move splash', 'move splash, move splash');
assert.equal(a.hp, a.maxhp);
assert(c.hp < c.maxhp);
assert(raw(0, 'taunt', 1).fails && !raw(0, 'taunt', 2).fails);
b.destroy();
""", state)


def test_earthquake_partner_penalty_matches_native_damage_in_search_and_rollouts():
    state = {"sides": [
        {"mons": [battler("Blissey", ["Splash"]), battler("Umbreon", ["Splash"])]},
        {"mons": [battler("Haxorus", ["Earthquake", "Dragon Claw"]), battler("Cresselia", ["Splash"])]},
    ]}
    node("""
const {prepareSearch, policyChoice} = require('./engine.js');
function check(ability, item, attacker, gravity, takesDamage) {
  data.sides[1].mons[0].set.ability = attacker;
  Object.assign(data.sides[1].mons[1].set, {ability, item});
  const prepared = prepareSearch(data, 0, {}), b = prepared.battle;
  if (gravity) b.field.addPseudoWeather('gravity', b.p1.active[0]);
  const root = prepared.run(0).theirs.find(plan => plan.choice === 'move 1, move 1');
  let picks = 0;
  for (let i = 0; i < 100; i++) {
    if (policyChoice(b, 1, () => (i + 0.5) / 100, 35)[0].id === 'earthquake') picks++;
  }
  const ally = b.p2.active[1], before = ally.hp;
  b.makeChoices('move splash, move splash', 'move earthquake, move splash');
  assert.equal(ally.hp < before, takesDamage);
  b.destroy();
  return [root.pre, picks];
}
const exposed = check('Pressure', '', '', false, true);
const immune = check('Levitate', '', '', false, false);
assert(immune[0] > exposed[0] && immune[1] > exposed[1]);
assert.deepEqual(check('Pressure', 'Air Balloon', 'Mold Breaker', false, false), immune);
assert.deepEqual(check('Telepathy', '', '', false, false), immune);
assert.deepEqual(check('Levitate', '', 'Mold Breaker', false, true), exposed);
assert.deepEqual(check('Levitate', 'Ability Shield', 'Mold Breaker', false, false), immune);
assert.deepEqual(check('Levitate', '', '', true, true), exposed);
""", state)


def test_absorbing_abilities_and_ability_shield_match_the_native_battle():
    state = {"sides": [
        {"mons": [battler("Haxorus", ["Thunderbolt", "Dragon Pulse"]), battler("Chansey", ["Splash"])]},
        {"mons": [battler("Jolteon", ["Splash"], "Volt Absorb"), battler("Umbreon", ["Splash"], hp=0),
                  battler("Lanturn", ["Splash"], "Volt Absorb")]},
    ]}
    node("""
const {slotOptions} = require('./engine.js');
for (const [ability, item, canHit] of [['', '', false], ['Mold Breaker', '', true], ['Mold Breaker', 'Ability Shield', false]]) {
  data.sides[0].mons[0].set.ability = ability;
  data.sides[1].mons[0].set.item = item;
  data.sides[1].mons[2].set.item = item;
  const b = build(data, 29), target = b.p2.active[0], hp = target.hp;
  const attack = slotOptions(b, 0, 0).find(o => o.id === 'thunderbolt' && o.target === 1);
  assert.equal(!attack.fails, canHit);
  b.makeChoices('move thunderbolt 1, move splash', 'move splash, pass');
  assert.equal(target.hp < hp, canHit);
  b.destroy();
}
""", state)
