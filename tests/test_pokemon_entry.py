"""Regression tests for loading observed entry effects and simulating real switch-ins."""

import json
import subprocess

import pytest

from agent.pokemon import simsearch


pytestmark = pytest.mark.skipif(not simsearch.available(), reason="Requires the starter's local simulator")


def run_engine(script, state=None):
    preamble = """
const assert = require('node:assert/strict');
const {build, clone, slotOptions, startBattle} = require('./engine.js');
const state = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
"""
    subprocess.run(["node", "-e", preamble + script], cwd=simsearch.SIM_DIR,
                   input=json.dumps(state), text=True, check=True, timeout=10)


def test_public_genders_reach_native_battles_clones_and_gender_dependent_moves():
    def team(side, names):
        return {f"{side}: {name}": {"species": name, "current_hp_fraction": 1} for name in names}

    ours = team("p2", ["Luxray", "Flutter Mane", "Eevee"])
    ours["p2: Eevee"].update(fainted=True, current_hp_fraction=0)
    theirs = team("p1", ["Luxray", "Iron Bundle"])
    obs = {"team": ours, "opponent_team": theirs, "active_pokemon": list(ours.values())[:2],
           "opponent_active_pokemon": list(theirs.values()), "protocol_log": [
               "|poke|p2|Luxray, L50, F|", "|poke|p1|Luxray, L50, M|", "|poke|p2|Eevee, L50, F|",
               "|poke|p1|Whimsicott, L50, M, shiny|", "|poke|p1|Urshifu-*, L50, F|",
               "|drag|p2a: Spark|Luxray, L50, M, shiny|100/100",
               "|replace|p1a: Shadow|Luxray, L50, F|100/100", "|turn|2",
           ]}
    names = ["Luxray", "Flutter Mane", "Eevee", "Iron Bundle", "Whimsicott", "Urshifu-Rapid-Strike"]
    cards = [{"species": name, "ability": "Rivalry" if name == "Luxray" else "", "moves": ["Tackle", "Attract"]}
             for name in names]
    opposite = simsearch.build_state(obs, cards)
    # The current seat observation can also supply the gender directly.
    theirs["p1: Luxray"]["gender"] = "MALE"
    same = simsearch.build_state(obs, cards)
    assert all(m["rosterSource"] == "preview_guess" for m in opposite["sides"][1]["mons"][2:])
    partial = simsearch.build_state({**obs, "protocol_log": []}, cards, preview={
        "your_roster": [{"species": "Eevee", "gender": "female"}],
    })
    assert partial["sides"][0]["mons"][2]["set"]["gender"] == "F"
    assert "gender" not in partial["sides"][0]["mons"][0]["set"]
    run_engine("""
for (const seed of [19, 72, 456]) {
  const damage = [];
  for (const [index, input] of state.entries()) {
    const loaded = build(input, seed);
    const b = clone(loaded);
    loaded.destroy();
    const [attacker, target] = [b.p1.active[0], b.p2.active[0]];
    assert.deepEqual(b.p1.pokemon.map(p => p.gender), ['M', '', 'F']);
    assert.equal(b.p1.pokemon[2].fainted, true);
    assert.equal(target.gender, index === 0 ? 'F' : 'M');
    assert.equal(b.p2.active[1].gender, '');
    const reserves = Object.fromEntries(b.p2.pokemon.slice(2).map(p => [p.species.name, p.gender]));
    assert.deepEqual(reserves, {Whimsicott: 'M', 'Urshifu-Rapid-Strike': 'F'});
    assert.equal(target.addVolatile('attract', attacker), index === 0);
    const move = b.dex.getActiveMove('Tackle');
    move.willCrit = false;
    b.randomizer = n => n;
    damage.push(b.actions.getDamage(attacker, target, move, true));
    b.destroy();
  }
  assert(damage[1] > damage[0], 'Rivalry must boost damage against the same gender');
}
""", [opposite, same])


def test_preview_uses_only_known_genders_on_the_correct_side():
    names = ["Gyarados", "Pikachu", "Flutter Mane", "Indeedee-F"]
    cards = [{"species": name, "moves": ["Protect"]} for name in names]
    cards[0].update(gender="F", _owner="ours")
    team = [{"species": name} for name in names]
    req = simsearch.lineup_request([team], [(team, 1)], cards)
    assert "gender" not in req["theirs"][0]["mons"][0]["set"]
    obs = {"your_roster": [{"species": "Indeedee-F", "gender": "male"}],
           "opponent_roster": [{"species": "Pikachu", "gender": "female"}], "protocol_log": [
               "|poke|p1|Gyarados, L50, M|", "|poke|p2|Gyarados, L50, F|", "|poke|p2|Pikachu, L50, shiny|",
           ]}
    simsearch.apply_preview_genders(req, obs, seat_position=1)
    assert [m["set"].get("gender") for m in req["ours"][0]] == ["F", None, "N", "F"]
    assert [m["set"].get("gender") for m in req["theirs"][0]["mons"]] == ["M", "F", "N", "F"]
    run_engine("""
const b = startBattle(state.ours[0], state.theirs[0].mons, 42);
assert.equal(b.p1.active[0].gender, 'F');
assert.deepEqual(b.p2.pokemon.map(p => p.gender), ['M', 'F', '', 'F']);
b.destroy();
""", req)


def test_entry_effects_fire_at_preview_and_on_real_switches_but_not_on_snapshot_load():
    run_engine("""
const mon = (species, ability, item = '') => ({set: {species, ability, item, moves: ['Splash']}, hpFrac: 1});
const ours = [mon('Gyarados', 'Intimidate'), mon('Rillaboom', 'Grassy Surge'),
              mon('Pelipper', 'Drizzle', 'Damp Rock'), mon('Magikarp', 'Swift Swim')];
const theirs = [mon('Iron Hands', 'Quark Drive'), mon('Milotic', 'Competitive')];
const opening = startBattle(ours, theirs, 42);
assert.equal(opening.p2.active[0].boosts.atk, -1);
assert.equal(opening.p2.active[1].boosts.spa, 2);
assert.equal(opening.field.terrain, 'grassyterrain');
opening.destroy();

// Even turn one can be an observation taken after the leads entered.
theirs[0].boosts = {atk: 0, accuracy: 1, evasion: -1};
const loaded = build({turn: 1, sides: [{mons: ours}, {mons: theirs}]}, 42);
assert(!loaded.log.some(l => l.startsWith('|-ability|') || l.startsWith('|-fieldstart|')));
const b = clone(loaded);
loaded.destroy();
assert.equal(b.p2.active[0].boosts.atk, 0);
assert.equal(b.p2.active[0].boosts.accuracy, 1);
assert.equal(b.p2.active[0].boosts.evasion, -1);
assert.equal(b.p2.active[1].boosts.spa, 0);
assert.equal(b.field.terrain, '');
const from = b.log.length;
b.makeChoices('switch 3, switch 4', 'move 1, move 1');
assert.equal(b.field.weather, 'raindance');
b.makeChoices('switch 3, switch 4', 'move 1, move 1');
assert.equal(b.p2.active[0].boosts.atk, -1);
assert.equal(b.p2.active[1].boosts.spa, 2);
assert.equal(b.field.terrain, 'grassyterrain');
const events = b.log.slice(from);
assert.equal(events.filter(l => l.startsWith('|-ability|p1a: Gyarados|Intimidate')).length, 1);
assert.equal(events.filter(l => l.startsWith('|-fieldstart|move: Grassy Terrain')).length, 1);
assert.equal(events.filter(l => l.startsWith('|-weather|RainDance|[from] ability: Drizzle')).length, 1);
b.destroy();
""")


def test_observed_ability_boosts_and_booster_energy_survive_loading_and_cloning():
    sets = {
        "Great Tusk": ("Protosynthesis", "Booster Energy"), "Iron Treads": ("Quark Drive", "Booster Energy"),
        "Rillaboom": ("Grassy Surge", ""), "Kingambit": ("Supreme Overlord", ""), "Magikarp": ("Swift Swim", ""),
    }
    cards = [{"species": name, "ability": ability, "item": item, "moves": ["Splash"]}
             for name, (ability, item) in sets.items()]
    ours = {f"p1: {name}": {"species": name, "current_hp_fraction": 1, "item": item}
            for name, item in (("Great Tusk", None), ("Iron Treads", "boosterenergy"))}
    ours["p1: Great Tusk"]["boosts"] = {"atk": -2, "accuracy": 1, "evasion": -1}
    foes = {f"p2: {name}": {"species": name, "current_hp_fraction": int(name != "Magikarp")}
            for name in ("Rillaboom", "Kingambit", "Magikarp")}
    obs = {
        "team": ours, "active_pokemon": list(ours.values()),
        "opponent_team": foes, "opponent_active_pokemon": list(foes.values())[:2],
        "protocol_log": [
            "|turn|2", "|-enditem|p1a: Great Tusk|Booster Energy",
            "|-activate|p1a: Great Tusk|ability: Protosynthesis|[fromitem]", "|-start|p1a: Great Tusk|protosynthesisatk",
            "|-fieldstart|move: Electric Terrain", "|-activate|p1b: Iron Treads|ability: Quark Drive",
            "|-start|p1b: Iron Treads|quarkdrivespe", "|-start|p2b: Kingambit|fallen1|[silent]", "|upkeep", "|turn|3",
        ],
    }
    board = simsearch.build_state(obs, cards)
    assert board is not None
    run_engine("""
const base = build(state, 42);
const b = clone(base);
base.destroy();
const [tusk, treads] = b.p1.active;
assert.equal(b.field.terrain, 'electricterrain');
assert.equal(tusk.item, '');
assert.equal(tusk.volatiles.protosynthesis.bestStat, 'atk');
assert.equal(tusk.volatiles.protosynthesis.fromBooster, true);
assert.equal(tusk.boosts.accuracy, 1);
assert.equal(tusk.boosts.evasion, -1);
assert.equal(treads.item, 'boosterenergy');
assert.equal(treads.volatiles.quarkdrive.bestStat, 'spe');
assert.equal(treads.volatiles.quarkdrive.fromBooster, false);
assert.equal(b.p2.active[1].abilityState.fallen, 1);
assert.equal(b.p2.totalFainted, 1);

// The held Booster Energy activates naturally only once the real terrain ends.
b.field.clearTerrain();
b.eachEvent('Update');
assert.equal(treads.item, '');
assert.equal(treads.volatiles.quarkdrive.fromBooster, true);
b.field.setWeather('raindance', tusk);
assert.equal(tusk.volatiles.protosynthesis.bestStat, 'atk');
b.destroy();
""", board)


def test_current_field_and_passive_ability_are_restored_with_a_partial_protocol():
    sets = {"Pelipper": "Drizzle", "Gengar": "Cursed Body", "Magikarp": "Swift Swim",
            "Gardevoir": "Trace", "Rillaboom": "Grassy Surge"}
    cards = [{"species": name, "ability": ability, "moves": ["Splash"]} for name, ability in sets.items()]
    ours = {f"p1: {name}": {"species": name, "current_hp_fraction": 1} for name in list(sets)[:3]}
    foes = {f"p2: {name}": {"species": name, "current_hp_fraction": 1} for name in list(sets)[3:]}
    foes["p2: Gardevoir"]["ability"] = "shadowtag"
    obs = {
        "team": ours, "active_pokemon": list(ours.values())[:2],
        "opponent_team": foes, "opponent_active_pokemon": list(foes.values()),
        "available_switches": [[ours["p1: Magikarp"]], [ours["p1: Magikarp"]]],
        "weather": {"SUNNYDAY": 4}, "fields": {"ELECTRIC_TERRAIN": 3}, "protocol_log": ["|turn|5"],
    }
    board = simsearch.build_state(obs, cards)
    assert board is not None
    run_engine("""
const b = build(state, 7);
assert.equal(b.field.weather, 'sunnyday');
assert.equal(b.field.terrain, 'electricterrain');
assert.equal(b.p2.active[0].ability, 'shadowtag');
assert.equal(b.p2.active[0].baseAbility, 'trace');
assert(!slotOptions(b, 0, 0).some(o => o.kind === 'switch'));
assert(slotOptions(b, 0, 1).some(o => o.kind === 'switch'));
b.destroy();
""", board)
    obs.update(weather={}, fields={}, protocol_log=["|-weather|SunnyDay", "|-fieldstart|move: Grassy Terrain"])
    cleared = simsearch.build_state(obs, cards)
    assert cleared["weather"] is None and cleared["terrain"] is None
