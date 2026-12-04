"""Exercise reconstruction review at the provider boundary and through the actual Node worker."""

import json
from copy import deepcopy
from time import monotonic, sleep

import httpx
import pytest

from altruagent import DecisionContext, GameState
from agent.pokemon import llm_client, match_log, simsearch
from agent.pokemon.battle_review import BattleReview
from agent.pokemon.policy import PokemonAgent

pytestmark = pytest.mark.skipif(not simsearch.available(), reason="Requires the starter's local simulator")
CTX = DecisionContext("review-test", None, "pokemon_vgc_doubles_draft", "me")


@pytest.fixture(autouse=True)
def enable_model_review(monkeypatch):
    monkeypatch.setenv("POKEMON_REBUILD_LLM_ENABLED", "true")


def fixture(extra=()):
    names = [["Eevee", "Meowth", "Pikachu"], ["Sylveon", "Tyranitar"]]
    def team(prefix, roster):
        return {f"{prefix}: {n}": {"species": n, "current_hp_fraction": 1, "active": i < 2}
                for i, n in enumerate(roster)}
    ours, theirs = team("p2", names[0]), team("p1", names[1])
    theirs["p1: Sylveon"].update(current_hp=31, max_hp=100, current_hp_fraction=.31)
    log = ["|poke|p1|Gyarados, L50, F", "|switch|p2a: Eevee|Eevee, L50, M|100/100",
           "|switch|p1b: Tyranitar|Tyranitar, L50, F|100/100",
           "|-weather|Sandstorm|[from] ability: Sand Stream|[of] p1b: Tyranitar",
           "|turn|1", *extra]
    obs = {"phase": "moving", "turn": 2, "clock": {"decision_seconds_left": 50, "bank_seconds_left": 400},
           "team": ours, "opponent_team": theirs, "active_pokemon": list(ours.values())[:2],
           "opponent_active_pokemon": list(theirs.values()), "force_switch": [False, False],
           "available_switches": [[{"species": "Pikachu"}]] * 2, "protocol_log": [*log, "|upkeep", "|turn|2"],
           "access_token": "private-observation-marker"}
    cards = [{"card_id": n.lower(), "species": n, "ability": "Sand Stream" if n == "Tyranitar" else "",
              "moves": ["Tackle", "Protect"]} for n in [*names[0], *names[1], "Gyarados"]]
    template = {"type": "doubles_turn", "slots": [
        {"slot": i, "options": [{"type": "move", "move_id": "tackle", "targets": [1]},
                                {"type": "switch", "species": "Pikachu"}]} for i in range(2)]}
    return obs, cards, template


def finding(kind, line, effect="", key="p2: Eevee"):
    return {"field": kind, "line": line, "effect": effect, "pokemon": key, "reason": "Observed in the cited event"}


def answer(data):
    return httpx.Response(200, json={"status": "completed", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": json.dumps(data)}]}]})


def run(board, review, *, ms=150):
    calls = []
    engine = simsearch.Engine(record_call=calls.append)
    try:
        result = engine.search(board, ms, {"depth": 1, "maxOurs": 4, "maxTheirs": 2},
                               review=review.inspect, deadline=monotonic() + 8)
        return result, calls[0]
    finally:
        engine.close()


def test_review_rebuilds_a_snapshot_missing_its_protocol_history(monkeypatch):
    monkeypatch.setenv("POKEMON_REBUILD_LLM_ENABLED", "false")
    obs, cards, _ = fixture([
        "|move|p2a: Eevee|Tackle|p1b: Tyranitar", "|-damage|p1b: Tyranitar|97/100",
        "|-enditem|p2a: Eevee|Sitrus Berry|[eat]",
    ])
    obs["opponent_team"]["p1: Tyranitar"]["current_hp_fraction"] = .97
    board = simsearch.build_state(obs, cards)
    board.pop("lastMove")
    for side in board["sides"]:
        side.pop("faintHistory")
        for m in side["mons"]:
            m.pop("history", None)
    review = BattleReview(obs, board, monotonic() + 5)
    result, call = run(board, review)
    assert result["rollouts"] > 0 and review.report["status"] == "corrected"
    assert [r["cmd"] for r in call["review_commands"]] == ["rebuild", "run"]
    assert call["initial_battle"]["state"]["lastMove"] is None
    assert call["battle"]["state"]["lastMove"]["move"] == "[Move:tackle]"
    initial = call["initial_battle"]["state"]["sides"][0]["pokemon"][0]
    final = call["battle"]["state"]["sides"][0]["pokemon"][0]
    assert initial["lastMoveUsed"] is None and final["lastMoveUsed"]["move"] == "[Move:tackle]"
    assert not initial["ateBerry"] and not initial["moveSlots"][0]["used"]
    assert final["lastItem"] == "sitrusberry" and final["ateBerry"] and final["moveSlots"][0]["used"]
    hit, = call["battle"]["state"]["sides"][1]["pokemon"][1]["attackedBy"]
    assert (hit["move"], hit["source"], hit["slot"], hit["thisTurn"]) == ("tackle", "[Pokemon:p1a]", "p1a", False)


def test_review_rejects_hp_that_projects_to_the_wrong_percent(monkeypatch):
    monkeypatch.setenv("POKEMON_REBUILD_LLM_ENABLED", "false")
    obs, cards, _ = fixture()
    next(c for c in cards if c["species"] == "Sylveon")["evs"] = {"hp": 252}
    obs["team"]["p2: Eevee"].update(current_hp=44, max_hp=130, current_hp_fraction=44/130)
    obs["opponent_team"]["p1: Sylveon"].update(current_hp=32, current_hp_fraction=.32)
    board = simsearch.build_state(obs, cards)
    assert board["sides"][0]["mons"][0]["observedHP"] == {"hp": 44, "max": 130}
    foe = board["sides"][1]["mons"][0]
    assert "observedHP" not in foe
    foe["hpFrac"] = .33
    review = BattleReview(obs, board, monotonic() + 5)
    result, call = run(board, review)
    initial = call["initial_battle"]["state"]["sides"][1]["pokemon"][0]
    assert abs(initial["hp"] / initial["maxhp"] - .32) < .01
    assert {"field": "p1: Sylveon.hpPercent", "loaded": 33, "expected": 32} in review.report["differences"]
    assert review.report["status"] == "corrected" and result["rollouts"] > 0
    frame = call["battle"]
    assert frame["opponent_hp_ranges"][0] == {"min": 63, "max": 64}
    assert frame["state"]["sides"][1]["pokemon"][0]["hp"] in (63, 64)
    assert frame["state"]["sides"][0]["pokemon"][0]["hp"] == 44


@pytest.mark.parametrize("percent,low,high", [(0, 0, 0), (1, 1, 2), (98, 196, 197), (99, 198, 201), (100, 202, 202)])
def test_public_hp_bounds_at_empty_and_full_health(monkeypatch, percent, low, high):
    monkeypatch.setenv("POKEMON_REBUILD_LLM_ENABLED", "false")
    obs, cards, _ = fixture()
    next(c for c in cards if c["species"] == "Gyarados")["evs"] = {"hp": 252}
    obs["opponent_team"]["p1: Gyarados"] = {
        "species": "Gyarados", "active": False, "current_hp": percent, "max_hp": 100,
        "current_hp_fraction": percent / 100, "fainted": percent == 0,
    }
    board = simsearch.build_state(obs, cards)
    _, call = run(board, BattleReview(obs, board, monotonic() + 5))
    frame = call["battle"]
    reserve = frame["state"]["sides"][1]["pokemon"][2]
    assert reserve["maxhp"] == 202 and low <= reserve["hp"] <= high
    assert frame["opponent_hp_ranges"][2] == {"min": low, "max": high}


def test_review_restores_sleep_evidence_before_search(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    obs, cards, _ = fixture(["|-status|p2a: Eevee|slp|[from] move: Rest", "|cant|p2a: Eevee|slp"])
    obs["team"]["p2: Eevee"]["status"] = "slp"
    board = simsearch.build_state(obs, cards)
    board["sides"][0]["mons"][0]["sleepTime"] = {"min": 4, "max": 4, "elapsed": 0}
    review = BattleReview(obs, board, monotonic() + 5)
    result, call = run(board, review)
    assert result["rollouts"] > 0 and review.report["status"] == "corrected"
    assert [c["cmd"] for c in call["review_commands"]] == ["rebuild", "run"]
    assert call["initial_battle"]["state"]["sides"][0]["pokemon"][0]["statusState"]["time"] == 4
    assert call["battle"]["state"]["sides"][0]["pokemon"][0]["statusState"]["time"] == 2


def test_model_grounded_effect_changes_the_actual_search_and_survives_provider_timeout(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-review-key")
    monkeypatch.setenv("OPENAI_SERVICE_TIER", "fast")
    obs, cards, _ = fixture(["|-start|p2a: Eevee|move: Ingrain"])
    board = simsearch.build_state(obs, cards)
    board["rootOptions"] = {0: [{"type": "switch", "species": "Pikachu"}],
                            1: [{"type": "move", "move_id": "tackle", "targets": [1]}]}
    known_line = obs["protocol_log"].index("|-start|p2a: Eevee|move: Ingrain")
    saved = {}
    def post(url, *, json: dict, headers, timeout):
        import json as serializer
        assert json["service_tier"] == "fast"
        prompt = serializer.loads(json["input"])
        assert "private-observation-marker" not in json["input"] and "offline-review-key" not in json["input"]
        assert prompt["protocol"][known_line] == [known_line, obs["protocol_log"][known_line]]
        assert prompt["input"]["sides"][0]["mons"][0]["key"] == "p2: Eevee"
        assert prompt["loaded"]["sides"][0]["pokemon"][0]["volatiles"] == {}
        assert prompt["observation"]["opponent_team"]["p1: Sylveon"]["max_hp"] == 100
        assert "requests" in prompt["loaded"] and prompt["direct_checks"] == []
        assert 0 < timeout <= 5
        # This takes longer than the entire test search budget.
        sleep(.18)
        return answer({"findings": [finding("volatile", known_line, "ingrain"),
                                    finding("item", known_line, key="p1: Gyarados")]})
    monkeypatch.setattr(llm_client.httpx, "post", post)
    review = BattleReview(obs, board, monotonic()+5, remembered=saved)
    result, call = run(board, review)
    assert review.report["status"] == "corrected" and review.report["llm_status"] == "completed"
    assert [r["result"] for r in review.report["findings"]] == ["grounded", "unverified"]
    assert [x["cmd"] for x in call["review_commands"]] == ["rebuild", "run"]
    assert not call["initial_battle"]["requests"][0]["active"][0].get("trapped")
    assert call["battle"]["requests"][0]["active"][0]["trapped"]
    # Only a switch was offered in slot zero. Ingrain removes that plan from the search itself.
    assert result["rollouts"] == 0 and not result["ranked"]
    assert not board["sides"][0]["mons"][0]["moveEffects"]
    monkeypatch.setattr(llm_client, "request_json", lambda *args: ("timeout", {}))
    again = BattleReview(obs, board, monotonic()+5, remembered=saved)
    _, retained = run(board, again)
    assert "ingrain" in retained["battle"]["state"]["sides"][0]["pokemon"][0]["volatiles"]
    obs["protocol_log"].append("|-end|p2a: Eevee|move: Ingrain")
    expired = BattleReview(obs, board, monotonic()+5, remembered=saved)
    result, valid = run(board, expired)
    assert not saved and [c["cmd"] for c in valid["review_commands"]] == ["run"]
    assert result["ranked"][0]["slots"][0]["type"] == "switch" and result["rollouts"] > 0


@pytest.mark.parametrize("provider", ["timeout", "invalid_response", "missing_key", "insufficient_time"])
def test_local_correction_still_runs_with_actual_search_budget(monkeypatch, provider):
    monkeypatch.setenv("OPENAI_API_KEY", "" if provider == "missing_key" else "test")
    contacted = []
    def reply(*args):
        contacted.append(True)
        return ("completed", {"bad": 1}) if provider == "invalid_response" else ("timeout", {})
    monkeypatch.setattr(llm_client, "request_json", reply)
    obs, cards, _ = fixture(["|move|p2a: Eevee|Protect|p2a: Eevee", "|-singleturn|p2a: Eevee|Protect"])
    board = simsearch.build_state(obs, cards)
    del board["fieldSources"]
    board["sides"][0]["mons"][0]["moveEffects"] = {}
    board["sides"][0]["mons"][0]["hpFrac"] = 0.1
    review = BattleReview(obs, board, monotonic() + (0 if provider == "insufficient_time" else 4))
    result, call = run(board, review)
    assert bool(contacted) == (provider in ("timeout", "invalid_response"))
    assert review.report["llm_status"] == provider and review.report["status"] == "corrected"
    assert result["rollouts"] > 0 and call["review_commands"][-1]["budget_ms"] == 150
    old = call["initial_battle"]["state"]
    new = call["battle"]["state"]
    assert old["field"]["weatherState"]["source"] == "[Pokemon:p1a]"
    assert new["field"]["weatherState"]["source"] == "[Pokemon:p2b]"
    assert new["sides"][0]["pokemon"][0]["volatiles"]["stall"]["counter"] == 3
    assert new["sides"][0]["pokemon"][0]["hp"] == new["sides"][0]["pokemon"][0]["maxhp"]
    assert new["sides"][1]["pokemon"][0]["maxhp"] != 100
    assert new["sides"][1]["pokemon"][0]["hp"] / new["sides"][1]["pokemon"][0]["maxhp"] == pytest.approx(.31, abs=.01)


def test_public_changes_are_rebuilt_before_rollouts_and_stale_items_are_rejected(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    obs, cards, _ = fixture(["|-start|p2a: Eevee|typechange|Water",
                             "|-item|p1a: Sylveon|Leftovers", "|-enditem|p1a: Sylveon|Leftovers",
                             "|-ability|p1a: Sylveon|Water Absorb"])
    board = simsearch.build_state(obs, cards)
    def reply(*args):
        sleep(.18)
        return "completed", {"findings": [
            finding("types", 5), finding("gender", 2, key="p1: Tyranitar"),
            finding("item", 6, key="p1: Sylveon"), finding("ability", 8, key="p1: Sylveon"),
        ]}
    monkeypatch.setattr(llm_client, "request_json", reply)
    review = BattleReview(obs, board, monotonic() + 5)
    result, call = run(board, review, ms=120)
    assert result["rollouts"] > 0 and review.report["wait_ms"] >= 170
    assert [f["result"] for f in review.report["findings"]] == ["grounded", "grounded", "superseded", "grounded"]
    ours, theirs = call["battle"]["state"]["sides"]
    assert ours["pokemon"][0]["types"] == ["Water"]
    assert theirs["pokemon"][0]["ability"] == "waterabsorb" and theirs["pokemon"][1]["gender"] == "F"
    assert call["review_commands"][-1]["budget_ms"] == 120


def test_weather_preserves_benched_setter_identity_and_original_slot(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    obs, cards, _ = fixture(["|switch|p1b: Gyarados|Gyarados, L50, F|100/100"])
    gyarados = {"species": "Gyarados", "current_hp_fraction": 1, "active": True}
    obs["opponent_team"]["p1: Tyranitar"]["active"] = False
    obs["opponent_team"]["p1: Gyarados"] = gyarados
    obs["opponent_active_pokemon"][1] = gyarados
    board = simsearch.build_state(obs, cards)
    board.pop("fieldSources")
    result, call = run(board, BattleReview(obs, board, monotonic() + 4))
    weather = call["battle"]["state"]["field"]["weatherState"]
    assert (weather["source"], weather["sourceSlot"]) == ("[Pokemon:p2c]", "p2b")
    assert result["rollouts"] > 0 and call["review_commands"][-1]["cmd"] == "run"


@pytest.mark.parametrize("provider", ["missing_key", "completed"])
def test_wrong_side_and_missing_spikes_are_corrected_before_search(monkeypatch, provider):
    monkeypatch.setenv("OPENAI_API_KEY", "test" if provider == "completed" else "")
    start = "|-sidestart|p2: us|Spikes"
    obs, cards, _ = fixture(["|move|p1b: Tyranitar|Spikes|p2a: Eevee", start])
    line = obs["protocol_log"].index(start)
    findings = [finding("other", line, "Spikes", "p1: Tyranitar"), finding("volatile", line, "Spikes"),
                finding("other", line - 1, "Spikes")]
    monkeypatch.setattr(llm_client, "request_json", lambda *args: ("completed", {"findings": findings}))
    obs.update(side_conditions={"SPIKES": 2}, opponent_side_conditions={})
    board = simsearch.build_state(obs, cards)
    del board["sides"][0]["conditions"]["spikes"]
    board["sides"][1]["conditions"]["spikes"] = {"layers": 1}
    review = BattleReview(obs, board, monotonic() + 4)
    result, call = run(board, review)
    assert review.report["status"] == "corrected" and review.report["llm_status"] == provider
    if provider == "completed":
        assert [x["result"] for x in review.report["findings"]] == ["checked_locally", "checked_locally", "unverified"]
    assert {d["field"] for d in review.report["differences"]} >= {"side0.spikes.layers", "side1.spikes.layers"}
    ours, theirs = call["battle"]["state"]["sides"]
    spikes = ours["sideConditions"]["spikes"]
    assert (spikes["layers"], spikes["sourceSlot"]) == (2, "p2b")
    assert "spikes" not in theirs["sideConditions"] and result["rollouts"] > 0


def test_public_gender_of_a_hypothetical_reserve_is_checked_without_a_model(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    obs, cards, _ = fixture()
    board = simsearch.build_state(obs, cards)
    reserve = next(m for m in board["sides"][1]["mons"] if m["set"]["species"] == "Gyarados")
    assert reserve["rosterSource"] == "preview_guess" and reserve["set"]["gender"] == "F"
    reserve["set"]["gender"] = "M"
    review = BattleReview(obs, board, monotonic() + 4)
    result, call = run(board, review)
    assert review.report["llm_status"] == "missing_key" and review.report["status"] == "corrected"
    assert {"field": "p1: Gyarados.gender", "loaded": "M", "expected": "F"} in review.report["differences"]
    assert [command["cmd"] for command in call["review_commands"]] == ["rebuild", "run"] and result["rollouts"] > 0
    assert call["battle"]["state"]["sides"][1]["pokemon"][2]["gender"] == "F"


@pytest.mark.parametrize("setting,key,status", [
    ("true", "", "missing_key"), ("false", "offline-test-key", "disabled"), (None, "offline-test-key", "disabled"),
])
def test_review_corrects_swapped_fainted_slots_before_search_without_a_provider(monkeypatch, setting, key, status):
    if setting is None:
        monkeypatch.delenv("POKEMON_REBUILD_LLM_ENABLED")
    else:
        monkeypatch.setenv("POKEMON_REBUILD_LLM_ENABLED", setting)
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setattr(llm_client, "request_json", lambda *args: pytest.fail("Unexpected model request"))
    obs, cards, _ = fixture(["|faint|p2b: Eevee", "|faint|p2a: Meowth"])
    for mon in obs["active_pokemon"]:
        mon.update(fainted=True, current_hp_fraction=0, active=False)
    obs.update(active_pokemon=[None, None], force_switch=[True, True])
    board = simsearch.build_state(obs, cards)
    mons = board["sides"][0]["mons"]
    mons[0], mons[1] = mons[1], mons[0]
    review = BattleReview(obs, board, monotonic() + 5)
    result, call = run(board, review)
    assert review.report["llm_status"] == status and review.report["status"] == "corrected"
    assert "wait_ms" not in review.report
    differences = {row["field"] for row in review.report["differences"]}
    assert {"side0.slot0.species", "side0.slot1.species"} <= differences
    assert [command["cmd"] for command in call["review_commands"]] == ["rebuild", "run"]
    assert [m["set"]["species"] for m in call["battle"]["state"]["sides"][0]["pokemon"][:2]] == ["Meowth", "Eevee"]
    assert result["rollouts"] > 0
    replacements = [s for plan in result["ranked"] for s in plan["slots"] if s["type"] == "switch"]
    assert {(s["slot"], s["from"]) for s in replacements} == {(0, "Meowth"), (1, "Eevee")}


def test_visible_positions_and_observation_only_traits_are_used_for_search(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    obs, cards, _ = fixture()
    obs["protocol_log"] = []
    obs["team"]["p2: Eevee"].update(gender="F", types=["WATER"])
    board = simsearch.build_state(obs, cards)
    ours = board["sides"][0]["mons"]
    ours[0]["set"]["gender"] = "M"
    ours[0], ours[1] = ours[1], ours[0]
    saved = {}
    monkeypatch.setattr(llm_client, "request_json", lambda *args: ("completed", {"findings": [
        finding("gender", -1), finding("ability", -1, key="p1: Sylveon")]}))
    review = BattleReview(obs, board, monotonic() + 4, remembered=saved)
    result, call = run(board, review)
    assert review.report["status"] == "corrected" and result["rollouts"] > 0
    assert [f["result"] for f in review.report["findings"]] == ["grounded", "unverified"]
    assert not saved
    assert call["initial_battle"]["state"]["sides"][0]["pokemon"][0]["set"]["species"] == "Meowth"
    actual = call["battle"]["state"]["sides"][0]["pokemon"]
    assert [p["set"]["species"] for p in actual[:2]] == ["Eevee", "Meowth"]
    assert actual[0]["gender"] == "F" and actual[0]["types"] == ["Water"]


def test_policy_withholds_search_on_confirmed_unresolved_effect_then_recovers(tmp_path, monkeypatch):
    monkeypatch.delenv("POKEMON_REBUILD_LLM_MAX_SECONDS", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-key")
    monkeypatch.setenv("POKEMON_LINEUP_LLM_ENABLED", "false")
    monkeypatch.setenv("POKEMON_REBUILD_LLM_ENABLED", "true")
    monkeypatch.setenv("POKEMON_TURN_LLM_ENABLED", "true")
    monkeypatch.setattr(match_log, "LOG_DIR", tmp_path / "logs")
    obs, cards, template = fixture(["|-start|p2a: Eevee|Substitute"])
    line = obs["protocol_log"].index("|-start|p2a: Eevee|Substitute")
    replies = [{"findings": [finding("volatile", line, "substitute")]}, {"choice": "0/0"}, {"findings": []}]
    requests = []
    def provider(body, _key, timeout):
        requests.append((body["text"]["format"]["name"], timeout))
        return "completed", replies.pop(0)
    monkeypatch.setattr(llm_client, "request_json", provider)
    agent = PokemonAgent(cache_path=tmp_path/"cards")
    agent._cards.observe({"available_cards": cards}, CTX.agent_id)
    search = agent._sim.search
    monkeypatch.setattr(agent._sim, "search", lambda board, ms, **kw: search(board, 180, {"depth": 1}, **kw))
    def decide():
        state = GameState.from_mcp_state({"session_id": CTX.session_id, "game_type": CTX.game_type,
            "observation": deepcopy(obs), "status": "in_progress", "is_current_actor": True,
            "legal_actions": {"actions": [{"action_id": "doubles_turn", "input": {"action": template}}]}})
        return agent.choose_action(state, CTX)
    try:
        assert decide()["type"] == "doubles_turn"
        obs["protocol_log"].extend(["|-end|p2a: Eevee|Substitute", "|upkeep", "|turn|3"])
        obs["turn"] = 3
        obs["clock"]["bank_seconds_left"] = 100
        assert decide()["type"] == "doubles_turn"
    finally:
        agent.close()
    rows = [json.loads(s) for s in next(match_log.LOG_DIR.rglob("*.jsonl")).read_text().splitlines()]
    first, second = rows
    assert [name for name, _ in requests] == ["battle_reconstruction", "doubles_action", "battle_reconstruction"]
    assert requests[0][1] == 30
    # The smaller bank allows 20 seconds total, including six for search and two for the worker.
    assert 2 <= requests[2][1] <= 12
    assert first["evaluation"]["rebuild_audit"]["status"] == "unresolved"
    assert [x["cmd"] for x in first["simulator_calls"][0]["review_commands"]] == ["rebuild"]
    assert first["evaluation"]["source"] == "llm_fallback"
    assert second["evaluation"]["source"] == "simulator" and second["evaluation"]["rollouts"] > 0
    assert second["evaluation"]["rebuild_audit"]["status"] == "checked"
