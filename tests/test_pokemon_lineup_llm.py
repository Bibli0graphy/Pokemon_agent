"""Team Preview prediction contracts, clocks and per-opening probabilities."""

import itertools
import json
import subprocess
from threading import Event
from time import monotonic
from unittest.mock import Mock

import httpx
import pytest

from agent.pokemon import lineup_llm, llm_client, simsearch


@pytest.fixture
def predictor(monkeypatch):
    monkeypatch.setenv("POKEMON_LINEUP_LLM_ENABLED", "true")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6-luna")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "medium")
    monkeypatch.delenv("OPENAI_SERVICE_TIER", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    return lineup_llm.LeadPredictor()


@pytest.fixture
def preview():
    names = ["Dragonite", "Porygon2", "Gyarados", "Torkoal", "Iron Hands", "Kingambit"]
    cards = [{"species": name, "moves": ["Protect"], "ability": "Pressure"} for name in names]
    mons = [{"set": card} for card in cards]
    groups = [
        {"mons": list(four), "w": i / 21}
        for i, four in enumerate(itertools.islice(itertools.combinations(mons, 4), 6), 1)
    ]
    obs = {"your_roster": [{"species": "Flutter Mane"}], "opponent_roster": cards, "seat_id": "private-seat"}
    return groups, obs, cards


def response(choices):
    return httpx.Response(200, json={"status": "completed", "output": [
        {"type": "reasoning"}, {"type": "message", "content": [{"type": "output_text", "text": json.dumps(choices)}]},
    ]})


@pytest.mark.parametrize(("available", "expected_timeout"), [(60.0, 50.0), (35.0, 35.0)])
def test_one_responses_call_preserves_each_original_group_and_reuses_it_on_retry(
    predictor, preview, monkeypatch, available, expected_timeout
):
    now = monotonic()
    monkeypatch.setattr(lineup_llm, "monotonic", lambda: now)
    choices = dict(zip((f"G{i}" for i in range(1, 7)), ["AC", "BD", "CD", "AD", "BC", "CD"]))
    post = Mock(return_value=response(choices))
    monkeypatch.setattr(llm_client.httpx, "post", post)
    opponents, obs, cards = preview
    expanded, report = predictor.expand(opponents, obs, cards, now + available)

    post.assert_called_once()
    assert post.call_args.args == ("https://api.openai.com/v1/responses",)
    request = post.call_args.kwargs
    assert request["timeout"] == pytest.approx(expected_timeout)
    assert request["headers"]["Authorization"] == "Bearer offline-test-key"
    body = request["json"]
    assert body["service_tier"] == "fast"
    assert body["model"] == "gpt-6-luna" and body["reasoning"] == {"effort": "medium"} and body["store"] is False
    prompt = json.loads(body["input"])
    assert "offline-test-key" not in json.dumps(body) and "private-seat" not in body["input"]
    assert prompt["our_six"][0]["species"] == "Flutter Mane"
    assert prompt["rival_six"][0]["moves"] == cards[0]["moves"]
    schema = body["text"]["format"]
    assert schema["strict"] and schema["schema"]["required"] == list(choices)
    assert set(schema["schema"]["properties"]["G1"]["enum"]) == set(choices.values())
    assert report["status"] == "used" and len(expanded) == 12
    for i, original in enumerate(opponents):
        rule, alternate = expanded[2 * i:2 * i + 2]
        mons, weight = original["mons"], original["w"]
        slot_names = prompt["rival_groups"][f"G{i + 1}"]
        assert rule["mons"] == mons
        assert [m["set"]["species"] for m in alternate["mons"][:2]] == [slot_names[k] for k in choices[f"G{i + 1}"]]
        assert {id(m) for m in alternate["mons"]} == {id(m) for m in mons}
        assert (rule["w"], alternate["w"]) == pytest.approx((weight * 0.7, weight * 0.3))
        assert rule["w"] + alternate["w"] == pytest.approx(weight)
    retried, second = predictor.expand(opponents, obs, cards, now)
    assert retried == expanded and second["cached"] and post.call_count == 1


def test_invalid_or_missing_pair_preserves_only_that_groups_full_weight(predictor, preview, monkeypatch):
    monkeypatch.setattr(llm_client.httpx, "post", Mock(return_value=response({
        "G1": "AB", "G2": "BA", "G3": "AA", "G4": ["AC"], "G6": "CD", "G7": "CD",
    })))
    opponents, obs, cards = preview
    expanded, report = predictor.expand(opponents, obs, cards, monotonic() + 10)
    assert report["status"] == "partial" and report["alternatives"] == 1 and len(expanded) == 7
    assert expanded[:5] == opponents[:5]
    assert expanded[5]["w"] + expanded[6]["w"] == pytest.approx(opponents[5]["w"])


def test_hidden_form_uses_the_same_seats_public_draft_without_reranking_the_four():
    ours = [{"species": name} for name in ("Pikachu", "Gyarados", "Dragonite", "Gengar")]
    rivals = [{"species": name} for name in ("Porygon2", "Urshifu", "Torkoal", "Kingambit")]
    obs = {"your_roster": ours, "opponent_roster": rivals}
    cards = [{**entry, "moves": ["Protect"]} for entry in ours + rivals if entry["species"] != "Urshifu"]
    form = {"species": "Urshifu-Rapid-Strike", "moves": ["Surging Strikes"], "_owner": "theirs"}
    original = [(rivals, 0.37)]
    assert simsearch.lineup_request([ours], original, [*cards, form]) is None
    request, resolved = lineup_llm.request_with_drafted_forms([ours], original, obs, [*cards, form])
    assert request["theirs"][0]["w"] == 0.37
    team = request["theirs"][0]["mons"]
    assert [mon["set"]["species"] for mon in team] == ["Porygon2", "Urshifu-Rapid-Strike", "Torkoal", "Kingambit"]
    assert resolved["opponent_roster"][1]["species"] == "Urshifu-Rapid-Strike"
    assert obs["opponent_roster"][1]["species"] == "Urshifu"
    for ambiguous in ([{**form, "_owner": "ours"}], [form, {**form, "species": "Urshifu"}]):
        assert lineup_llm.request_with_drafted_forms([ours], original, obs, [*cards, *ambiguous])[0] is None


@pytest.mark.parametrize(("reply", "status"), [
    (httpx.Response(401, text="offline-test-key"), "http_401"),
    (httpx.Response(429), "http_429"),
    (httpx.Response(200, text="invalid"), "invalid_response"),
    (httpx.Response(200, json={"status": "incomplete", "output": []}), "invalid_response"),
    (httpx.ReadTimeout("read timed out"), "timeout"),
    (httpx.ConnectError("connection failed"), "network_error"),
])
def test_provider_failure_retains_exact_rule_request_and_keeps_errors_private(predictor, preview, monkeypatch, reply, status):
    post = Mock(side_effect=reply) if isinstance(reply, Exception) else Mock(return_value=reply)
    monkeypatch.setattr(llm_client.httpx, "post", post)
    opponents, obs, cards = preview
    result, report = predictor.expand(opponents, obs, cards, monotonic() + 10)
    assert result is opponents and report["status"] == status
    assert "offline-test-key" not in json.dumps(report)


@pytest.mark.parametrize(("enabled", "key", "seconds", "status"), [
    ("false", "test", 40, "disabled"), ("true", "", 40, "missing_key"), ("true", "test", 1, "insufficient_time"),
])
def test_disabled_missing_key_and_short_clock_make_no_request(preview, monkeypatch, enabled, key, seconds, status):
    monkeypatch.setenv("POKEMON_LINEUP_LLM_ENABLED", enabled)
    monkeypatch.setenv("OPENAI_API_KEY", key)
    post = Mock()
    monkeypatch.setattr(llm_client.httpx, "post", post)
    opponents, obs, cards = preview
    result, report = lineup_llm.LeadPredictor().expand(opponents, obs, cards, monotonic() + seconds)
    assert result is opponents and report["status"] == status
    post.assert_not_called()


def test_wall_clock_timeout_returns_while_the_http_request_is_still_waiting(monkeypatch):
    release = Event()

    def slow_post(*args, **kwargs):
        release.wait(2)
        return response({"G1": "CD"})

    monkeypatch.setattr(llm_client.httpx, "post", slow_post)
    try:
        assert llm_client.request_json({}, "offline-test-key", 0.03) == ("timeout", {})
    finally:
        release.set()


@pytest.mark.skipif(not simsearch.available(), reason="Requires the starter's local simulator")
def test_an_extra_rollout_does_not_reweight_one_of_the_openings():
    program = """
const assert = require('node:assert/strict');
const { evalLineups } = require('./engine');
const team = (names, move) => names.map(species => ({set: {species, moves: [move]}}));
const ours = team(['Garchomp','Dragonite','Salamence','Flygon'], 'Dragon Claw');
const weak = team(['Metapod','Kakuna','Wurmple','Caterpie'], 'Splash');
const strong = team(['Flutter Mane','Hatterene','Primarina','Gardevoir'], 'Dazzling Gleam');
function run(a, b, rounds, budget) {
  let tick = 0;
  return evalLineups({ours: [ours], theirs: [{mons: weak, w: a}, {mons: strong, w: b}],
    rolls: rounds, depth: 3, ms: budget, weightByOpening: true}, () => tick++);
}
const first = run(1, 0, 2, 100).values[0];
const second = run(0, 1, 1, 100).values[0];
const partial = run(0.7, 0.3, 2, 3);
assert.notEqual(first, second);
assert.equal(partial.rollouts, 3);
assert.equal(partial.coveredMatchups, 2);
assert.ok(Math.abs(partial.values[0] - (0.7 * first + 0.3 * second)) < 1e-12);
"""
    subprocess.run(["node", "-e", program], cwd=simsearch.SIM_DIR, check=True)


@pytest.mark.skipif(not simsearch.available(), reason="Requires the starter's local simulator")
def test_preview_risk_uses_opening_means_and_fractional_probability_at_the_cutoff():
    program = """
const assert = require('node:assert/strict');
const {scoreLineupOpenings} = require('./engine');
// Unequal sample counts and unnormalized weights. The hardest opening lost
// some games and still has a nonzero mean. The next opening straddles 25%.
const cells = [{sum: 9, count: 10}, {sum: 6, count: 10}, {sum: 1, count: 5}, {sum: 0, count: 0}];
const foes = [2, 7, 1, 0].map(w => ({w}));
const scores = scoreLineupOpenings(cells, foes);
assert.ok(Math.abs(scores.mean - 0.62) < 1e-12);
assert.ok(Math.abs(scores.lowerQuarter - 0.44) < 1e-12);
assert.equal(scores.worstOpening, 0.2);
const unobserved = scoreLineupOpenings(cells, [2, 7, 1, 1].map(w => ({w})));
assert.equal(unobserved.lowerQuarter, null);
assert.equal(unobserved.worstOpening, null);
const genuineLoss = scoreLineupOpenings([{sum: 0, count: 8}, {sum: 8, count: 8}], [{w: 1}, {w: 3}]);
assert.equal(genuineLoss.lowerQuarter, 0);
assert.equal(genuineLoss.mean, 0.75);
"""
    subprocess.run(["node", "-e", program], cwd=simsearch.SIM_DIR, check=True)
