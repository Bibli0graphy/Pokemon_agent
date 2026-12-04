"""Compare reconstructed effect timers with the public protocol and a running Gen 9 battle."""

import json
import subprocess

import pytest

from agent.pokemon import simsearch


def board(log, *, second_lead="Klefki", **fields):
    sets = [
        ("Pelipper", "Drizzle", "Damp Rock", ["Splash", "Tailwind"]),
        ("Klefki", "Prankster", "Light Clay", ["Splash", "Reflect", "Light Screen"]),
        ("Whimsicott", "Prankster", "Focus Sash", ["Splash", "Tailwind"]),
        ("Rillaboom", "Grassy Surge", "Terrain Extender", ["Splash"]),
        ("Porygon2", "Analytic", "Eviolite", ["Splash", "Trick Room"]),
    ]
    cards = [dict(species=s, ability=a, item=i, moves=m) for s, a, i, m in sets]
    mons = {s: dict(species=s, item=i, current_hp_fraction=1) for s, _, i, _ in sets}
    ours = {f"p1: {s}": mons[s] for s in ("Pelipper", "Klefki", "Whimsicott")}
    foes = {f"p2: {s}": mons[s] for s in ("Rillaboom", "Porygon2")}
    bench = mons["Klefki" if second_lead == "Whimsicott" else "Whimsicott"]
    state = simsearch.build_state({
        "team": ours, "opponent_team": foes, "active_pokemon": [mons["Pelipper"], mons[second_lead]],
        "opponent_active_pokemon": list(foes.values()), "available_switches": [[bench], [bench]],
        "protocol_log": log, **fields,
    }, cards)
    assert state is not None
    return state


def test_screens_keep_the_item_at_cast_and_failed_repeats_do_not_refresh():
    log = [
        "|turn|1", "|move|p1b: Klefki|Light Screen|p1b: Klefki", "|-sidestart|p1: us|move: Light Screen",
        "|-enditem|p1b: Klefki|Light Clay|[from] move: Knock Off",
        "|turn|3", "|move|p1b: Klefki|Reflect|p1b: Klefki", "|-sidestart|p1: us|Reflect",
        "|turn|4", "|move|p1b: Klefki|Light Screen||[still]", "|-fail|p1b: Klefki",
        "|switch|p1b: Whimsicott|Whimsicott|100/100",
    ]
    observed = {"LIGHT_SCREEN": 1, "REFLECT": 3}

    def screens(lines):
        return board(lines, second_lead="Whimsicott", side_conditions=observed)["sides"][0]["conditions"]

    assert screens(log) == {"lightscreen": 5, "reflect": 4}
    assert screens([*log, "|upkeep"]) == {"lightscreen": 4, "reflect": 3}
    assert screens([*log, "|upkeep", "|turn|5"]) == {"lightscreen": 4, "reflect": 3}
    swapped = board([*log, "|-swapsideconditions"])
    assert swapped["sides"][0]["conditions"] == {}
    assert swapped["sides"][1]["conditions"] == {"lightscreen": 5, "reflect": 4}


def test_spikes_layers_follow_successful_placements_removal_and_court_change():
    start = "|-sidestart|p1: us|Spikes"
    first = ["|turn|1", "|move|p2a: Rillaboom|Spikes|p1a: Pelipper", start]
    repeat = ["|turn|2", "|move|p2b: Porygon2|Spikes|p1a: Pelipper", start]
    failed = ["|move|p2b: Porygon2|Spikes|p1a: Pelipper", "|-fail|p2b: Porygon2"]
    assert board(first + failed)["sides"][0]["conditions"]["spikes"] == {"layers": 1}
    stacked = first + repeat + [start, "|upkeep", "|turn|14"]
    sided = board(stacked)["sides"]
    assert sided[0]["conditions"]["spikes"] == {"layers": 3}
    assert sided[0]["conditionSources"]["spikes"] == {"side": 1, "index": 0, "slot": 0}
    swapped = board(stacked + ["|-swapsideconditions"])["sides"]
    assert "spikes" not in swapped[0]["conditions"]
    assert swapped[1]["conditions"]["spikes"] == {"layers": 3}
    cleared = stacked + ["|-sideend|p1: us|Spikes|[from] move: Rapid Spin"]
    assert "spikes" not in board(cleared)["sides"][0]["conditions"]
    assert board(cleared + repeat)["sides"][0]["conditions"]["spikes"] == {"layers": 1}
    # A current map also resolves missing history or a missed removal.
    assert board(first, side_conditions={"SPIKES": 2})["sides"][0]["conditions"]["spikes"] == {"layers": 2}
    assert "spikes" not in board(first, side_conditions={})["sides"][0]["conditions"]


def test_activation_after_upkeep_replacement_and_explicit_removal():
    log = [
        "|turn|3", "|-fieldstart|move: Psychic Terrain", "|upkeep",
        "|switch|p2a: Rillaboom|Rillaboom|100/100",
        "|-fieldstart|move: Grassy Terrain|[from] ability: Grassy Surge|[of] p2a: Rillaboom",
    ]
    for extra in ([], ["|turn|4"]):
        state = board([*log, *extra], fields={"GRASSY_TERRAIN": 3})
        assert (state["terrain"], state["terrainLeft"]) == ("grassyterrain", 8)
    assert board([*log, "|turn|4", "|upkeep"])["terrainLeft"] == 7
    assert board([*log, "|-fieldend|move: Grassy Terrain"])["terrain"] is None


@pytest.mark.parametrize(("name", "item", "effect"), [
    ("RainDance", "Damp Rock", "raindance"), ("SunnyDay", "Heat Rock", "sunnyday"),
    ("Sandstorm", "Smooth Rock", "sandstorm"), ("Snowscape", "Icy Rock", "snowscape"),
    ("Hail", "Icy Rock", "hail"),
])
def test_weather_uses_the_setters_item_and_ignores_upkeep_announcements(name, item, effect):
    log = [
        "|turn|1", f"|-item|p2b: Porygon2|{item}", f"|move|p2b: Porygon2|{name}|p2b: Porygon2",
        f"|-weather|{name}", f"|-weather|{name}|[upkeep]", "|upkeep", "|turn|2",
        f"|-enditem|p2b: Porygon2|{item}", f"|-weather|{name}|[upkeep]", "|upkeep",
    ]
    state = board(log)
    assert (state["weather"], state["weatherLeft"]) == (effect, 6)
    assert board([*log, "|-weather|none"])["weather"] is None
    fresh = board([*log, "|-weather|none", "|turn|3", f"|move|p2b: Porygon2|{name}|p2b: Porygon2", f"|-weather|{name}"])
    assert fresh["weatherLeft"] == 5


def test_partial_protocol_uses_activation_turns_and_explicit_presence():
    fields = {"ELECTRIC_TERRAIN": 0, "TRICK_ROOM": 3}
    state = board(["|turn|4", "|upkeep"], fields=fields, weather={"SNOW": 3}, side_conditions={"TAILWIND": 2})
    assert (state["weather"], state["weatherLeft"], state["terrainLeft"], state["trickRoom"]) == ("snowscape", 3, 1, 3)
    assert state["sides"][0]["conditions"] == {"tailwind": 1}
    # Without a visible setter, an active screen after five completed turns proves an extension.
    assert board(["|turn|7"], opponent_side_conditions={"AURORA_VEIL": 1})["sides"][1]["conditions"] == {"auroraveil": 2}
    log = ["|turn|3", "|-fieldstart|move: Trick Room|[of] p2b: Porygon2"]
    assert board([*log, "|turn|4", "|-fieldend|move: Trick Room"])["trickRoom"] == 0
    assert board(log, fields={})["trickRoom"] == 0


def test_weather_first_seen_at_upkeep_keeps_counting_and_prefers_the_published_start():
    log = ["|turn|3", "|-weather|RainDance|[upkeep]", "|upkeep", "|turn|4"]
    assert board(log)["weatherLeft"] == 4
    log.extend(["|-weather|RainDance|[upkeep]", "|upkeep", "|turn|5"])
    assert board(log)["weatherLeft"] == 3
    assert board(log, weather={"RAINDANCE": 2})["weatherLeft"] == 2


def test_aurora_veil_and_explicit_persistent_effects():
    log = [
        "|turn|1", "|-weather|Snowscape", "|move|p1b: Klefki|Aurora Veil|p1b: Klefki",
        "|-sidestart|p1: us|move: Aurora Veil", "|-sidestart|p2: them|move: Tailwind|[persistent]",
        "|-fieldstart|move: Trick Room|[of] p2b: Porygon2|[persistent]", "|turn|4", "|upkeep",
    ]
    state = board(log)
    assert state["sides"][0]["conditions"] == {"auroraveil": 4}
    assert state["sides"][1]["conditions"] == {"tailwind": 2}
    assert state["trickRoom"] == 3
    state = board([*log, "|-sideend|p1: us|move: Aurora Veil", "|-fieldend|move: Trick Room"])
    assert state["sides"][0]["conditions"] == {} and state["trickRoom"] == 0


def node(script, data):
    if not simsearch.available():
        pytest.skip("Requires the starter's local simulator")
    preamble = """
const {startBattle, build, clone} = require('./engine.js');
const assert = require('node:assert/strict');
const data = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
"""
    return subprocess.run(["node", "-e", preamble + script], cwd=simsearch.SIM_DIR, input=json.dumps(data),
                          text=True, stdout=subprocess.PIPE, timeout=15, check=True).stdout


def test_spikes_entry_damage_on_a_search_clone_uses_the_layer_count_and_boots():
    states = [board(["|turn|14"], side_conditions={"SPIKES": n}) for n in (1, 2, 3)]
    node("""
for (const [index, state] of data.entries()) {
  for (const boots of [false, true]) {
    const reserve = state.sides[0].mons[2];
    reserve.currentItem = reserve.set.item = boots ? 'heavydutyboots' : 'focussash';
    const base = build(state, 23);
    assert.equal(base.p1.sideConditions.spikes.layers, index + 1);
    assert.equal(base.p1.sideConditions.spikes.duration, undefined);
    const b = clone(base), entrant = b.p1.pokemon[2], hp = entrant.hp;
    b.makeChoices('move splash, switch 3', 'move splash, move splash');
    assert.equal(b.p1.active[1], entrant);
    assert.equal(hp - entrant.hp, boots ? 0 : Math.floor(hp * [3, 4, 6][index] / 24));
    assert.equal(b.p1.sideConditions.spikes.layers, index + 1);
    b.destroy();
    base.destroy();
  }
}
""", states)


def test_loaded_battle_and_search_clone_expire_on_the_same_turns_as_uninterrupted_play():

    played = json.loads(node("""
const b = startBattle(data.sides[0].mons, data.sides[1].mons, 42);
b.makeChoices('move tailwind, move reflect', 'move splash, move trickroom');
b.makeChoices('move splash, move lightscreen', 'move splash, move splash');
b.makeChoices('move splash, move splash', 'move splash, move splash');
assert.equal(b.turn, 4);
console.log(JSON.stringify({log: b.log, saved: JSON.stringify(b.toJSON())}));
b.destroy();
""", board([])))
    state = board(played["log"], side_conditions={"TAILWIND": 1, "REFLECT": 1, "LIGHT_SCREEN": 2},
                  fields={"GRASSY_TERRAIN": 0, "TRICK_ROOM": 1}, weather={"RAINDANCE": 0})
    node("""
const reference = clone(data.saved), base = build(data.state, 21), copy = clone(base);
function timers(b) {
  const s = b.p1.sideConditions, f = b.field;
  return [s.tailwind, s.reflect, s.lightscreen, f.terrainState, f.weatherState, f.pseudoWeather.trickroom]
    .map(v => v?.duration || 0);
}
assert.deepEqual(timers(reference), [1, 5, 6, 5, 5, 2]);
for (let turn = 4; turn <= 10; turn++) {
  for (const b of [base, copy]) assert.deepEqual(timers(b), timers(reference));
  for (const b of [reference, base, copy]) {
    assert.equal(b.turn, turn);
    b.makeChoices('move splash, move splash', 'move splash, move splash');
  }
}
assert.deepEqual(timers(copy), [0, 0, 0, 0, 0, 0]);
for (const b of [reference, base, copy]) b.destroy();
""", {"state": state, "saved": played["saved"]})
