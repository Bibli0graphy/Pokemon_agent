"""Exercise the battle fallback at its actual HTTP boundary without contacting a provider."""

import json
from unittest.mock import Mock

import httpx
import pytest

from altruagent import DecisionContext, GameState
from agent.pokemon import actions, battle, llm_client, match_log, simsearch, turn_llm
from agent.pokemon.policy import PokemonAgent

GAME = "pokemon_vgc_doubles_draft"
CTX = DecisionContext(session_id="local", tournament_id=None, game_type=GAME, agent_id="me")
CLOCK = {"decision_seconds_left": 50, "bank_seconds_left": 400}
PRIVATE = "private-platform-marker"


def state(obs, template, action_id=None):
    return GameState.from_mcp_state({
        "session_id": "local", "game_type": GAME, "state_version": 1, "phase": "moving",
        "status": "in_progress", "is_current_actor": True, "access_token": PRIVATE, "observation": obs,
        "legal_actions": {"actions": [{"action_id": action_id or template["type"], "input": {"action": template}}]},
    })


def response(code):
    return httpx.Response(200, json={"status": "completed", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": json.dumps({"choice": code})}]}
    ]})


def evaluation():
    records, = (match_log.LOG_DIR / "local").glob("*.jsonl")
    return [r["evaluation"] for line in records.read_text().splitlines() if (r := json.loads(line))["event"] == "decision"][-1]


@pytest.fixture
def policy(tmp_path, monkeypatch):
    monkeypatch.setattr(match_log, "LOG_DIR", tmp_path / "logs")
    # These fallback tests stub the board and worker, which never emits a snapshot for review.
    monkeypatch.setattr("agent.pokemon.policy.BattleReview",
                        Mock(return_value=Mock(report={"status": "awaiting_snapshot"})))
    monkeypatch.setenv("POKEMON_LINEUP_LLM_ENABLED", "false")
    monkeypatch.setenv("POKEMON_TURN_LLM_ENABLED", "true")
    monkeypatch.setenv("POKEMON_REBUILD_LLM_ENABLED", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6-luna")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "medium")
    monkeypatch.setenv("OPENAI_SERVICE_TIER", "fast")
    agent = PokemonAgent(cache_path=tmp_path / "cards.db")
    yield agent
    agent.close()


def test_full_seat_context_pivot_fallback_and_simulator_recovery(policy, monkeypatch):
    engine = Mock(usable=False)
    monkeypatch.setattr(policy, "_sim", engine)
    card = {"card_id": "match-only", "species": "Slowbro", "item": "Sitrus Berry", "ability": "Regenerator",
            "nature": "Bold", "level": 50, "evs": {"def": 252}, "ivs": {"atk": 0}, "moves": ["Psychic"]}
    draft = {"available_cards": [card], "rosters": {"me": [], "rival": [{"species": "Slowbro", "card_id": "match-only"}]},
             "picks": [{"seat_id": "rival", "pick_number": 1, "card_id": "match-only"}]}
    policy.choose_action(state(draft, {"type": "draft_pick"}, "draft_pick:match-only"), CTX)
    names = ["Rillaboom", "Sylveon", "Quagsire", "Magikarp", "Gengar", "Pelipper"]
    preview = {"your_roster": [{"species": n} for n in names], "opponent_roster": [{"species": "Slowbro", "moves": []}],
               "extra_preview_field": True, "clock": CLOCK}
    bring = policy.choose_action(state(preview, {"type": "select_lineup", "roster": names}), CTX)
    left = {"species": "Rillaboom", "current_hp": 100}
    right = {"species": "Sylveon", "current_hp": 54, "boosts": {"spa": 1}}
    common = {"turn": 4, "clock": CLOCK, "force_switch": [False, False], "active_pokemon": [left, right],
              "opponent_active_pokemon": [{"species": "Slowbro"}, None], "team": {"p1: Rillaboom": left},
              "opponent_team": {"p2: Slowbro": {"species": "Slowbro", "status": "par", "item": "unknown_item"}}}
    regular = {"type": "doubles_turn", "slots": [
        {"slot": 0, "options": [{"type": "move", "move_id": "uturn", "targets": [1, 2]}]},
        {"slot": 1, "options": [{"type": "move", "move_id": "psychic", "targets": [1]}]},
    ]}
    ranked = {"ranked": [{"slots": [
        {"slot": 0, "type": "move", "move_id": "uturn", "target": 1},
        {"slot": 1, "type": "move", "move_id": "psychic", "target": 1},
    ]}]}
    engine.usable = True
    monkeypatch.setattr(simsearch, "build_state", lambda *args, **kwargs: {})
    engine.search.side_effect = [ranked, {"ranked": []}, ranked]
    post = Mock(return_value=response("1/0"))
    monkeypatch.setattr(llm_client.httpx, "post", post)
    before = ["|turn|3", "|move|p1a: Rillaboom|Wish|p1a: Rillaboom", "|turn|4"]
    first = policy.choose_action(state({**common, "protocol_log": before}, regular), CTX)
    assert evaluation()["source"] == "simulator"
    post.assert_not_called()
    more = ["|move|p1a: Rillaboom|U-turn|p2a: Slowbro"]
    policy.on_action_result({"accepted": True, "state": {"observation": {"protocol_log": before + more}}}, CTX)
    extra = ["|-damage|p2a: Slowbro|61/100"]
    pivot = {**common, "force_switch": [True, False], "fields": {"TRICK_ROOM": 3}, "weather": {"RAINDANCE": 3},
             "side_conditions": {"REFLECT": 2}, "opponent_side_conditions": {"TAILWIND": 3},
             "available_switches": [[{"species": "Quagsire"}, {"species": "Magikarp"}], []],
             "available_moves": [[], []], "protocol_log": more + extra, "unknown_future_game_field": {"layers": 2},
             "token": PRIVATE}
    replacement = {"type": "doubles_turn", "slots": [
        {"slot": 0, "options": [{"type": "switch", "species": n} for n in ("Quagsire", "Magikarp")]},
        {"slot": 1, "options": [{"type": "pass"}]}], "notice": "Replace the pivot."}
    result = policy.choose_action(state(pivot, replacement), CTX)
    assert result == {"type": "doubles_turn", "slot_0": {"type": "switch", "species": "Magikarp"}, "slot_1": {"type": "pass"}}
    assert evaluation()["source"] == "llm_fallback" and evaluation()["simulator_status"] == "no_legal_plan"
    post.assert_called_once()
    args = post.call_args.kwargs
    assert post.call_args.args == ("https://api.openai.com/v1/responses",)
    assert 0 < args["timeout"] <= 47 and args["headers"]["Authorization"] == "Bearer offline-test-key"
    body = args["json"]
    assert body["service_tier"] == "fast"
    assert body["store"] is False and body["model"] == "gpt-6-luna" and body["reasoning"] == {"effort": "medium"}
    assert PRIVATE not in body["input"] and "offline-test-key" not in body["input"]
    data = json.loads(body["input"])
    assert data["observation"] == {k: v for k, v in pivot.items() if k != "token"}
    assert data["team_preview"]["observation"] == preview and data["team_preview"]["our_lineup"] == bring
    assert data["public_draft"]["cards"] == [{**card, "_owner": "theirs"}]
    assert data["public_draft"]["picks"] == [{"pick_number": 1, "card_id": "match-only", "side": "theirs"}]
    assert data["our_prior_choices"] == [{"turn": 4, "action": first, "receipt": {"accepted": True}}]
    assert data["committed_moves_this_turn"]["sylveon"] == first["slot_1"]
    assert data["earlier_and_current_logs"]["protocol_log"] == before + more + extra
    assert data["action_template"] == replacement
    assert body["text"]["format"]["schema"]["properties"]["choice"]["enum"] == ["0/0", "1/0"]

    policy.choose_action(state({**common, "turn": 5, "protocol_log": before + more + extra + ["|turn|5"]}, regular), CTX)
    assert evaluation()["source"] == "simulator" and post.call_count == 1 and engine.search.call_count == 3


def two_slots():
    return {"type": "doubles_turn", "slots": [
        {"slot": 0, "options": [{"type": "move", "move_id": "psychic", "targets": [-2, 1, 2]}]},
        {"slot": 1, "options": [{"type": "pass"}]},
    ]}


@pytest.mark.parametrize("source", ["simulator", "llm_fallback", "battle_heuristic", "legal_fallback"])
def test_iron_hands_cannot_choose_its_partner_in_the_logged_endgame(policy, monkeypatch, source):
    gleam = {"type": "move", "move_id": "dazzlinggleam", "targets": [0]}
    combat = {"type": "move", "move_id": "closecombat", "targets": [-1, 1, 2], "target_options": [
        {"target": -1, "side": "ally", "species": "screamtail"},
        {"target": 1, "side": "opponent", "species": "rillaboom"},
        {"target": 2, "side": "opponent", "species": None},
    ]}
    template = {"type": "doubles_turn", "slots": [{"slot": 0, "options": [gleam]}, {"slot": 1, "options": [combat]}]}
    obs = {"clock": CLOCK, "turn": 5, "active_pokemon": [{"species": "screamtail"}, {"species": "ironhands"}],
           "opponent_active_pokemon": [{"species": "rillaboom", "current_hp_fraction": 0.11}, None]}
    engine = Mock(usable=source == "simulator")
    # Even an old worker ranking the ally first must have its answer checked at the Python boundary.
    engine.search.return_value = {"rollouts": 2, "ranked": [{"slots": [
        {"slot": 0, "type": "move", "move_id": "dazzlinggleam", "target": 0},
        {"slot": 1, "type": "move", "move_id": "closecombat", "target": t},
    ]} for t in (-1, 1)]}
    monkeypatch.setattr(policy, "_sim", engine)
    monkeypatch.setattr(simsearch, "build_state", lambda *args, **kwargs: {})
    policy._turn_fallback.enabled = source == "llm_fallback"
    post = Mock(return_value=response("0/0"))
    monkeypatch.setattr(llm_client.httpx, "post", post)
    if source == "legal_fallback":
        monkeypatch.setattr(battle, "choose_turn", lambda *args, **kwargs: None)

    plan = policy.choose_action(state(obs, template), CTX)
    assert evaluation()["source"] == source
    assert plan["slot_1"] == {"type": "move", "move_id": "closecombat", "target": 1}
    if source == "simulator":
        option, = engine.search.call_args.args[0]["rootOptions"][1]
        assert option["targets"] == [1] and option["target_options"] == [combat["target_options"][1]]
    if source == "llm_fallback":
        payload = json.loads(post.call_args.kwargs["json"]["input"])
        assert payload["slot_menu"][1] == [plan["slot_1"]]
        assert payload["action_template"]["slots"][1]["options"][0]["targets"] == [-1, 1, 2]


def test_filter_keeps_support_and_a_safe_pair_when_slots_share_the_only_switch():
    reserve = {"type": "switch", "species": "Porygon2"}
    heal = {"type": "move", "move_id": "pollenpuff", "targets": [-2, 1, 2]}
    help_ally = {"type": "move", "move_id": "helpinghand", "targets": [-1]}
    pulse = {"type": "move", "move_id": "healpulse", "targets": [-1, 1]}
    split = {"type": "move", "move_id": "painsplit", "targets": [-1, 1]}
    quake = {"type": "move", "move_id": "earthquake", "targets": [0]}
    toss = {"type": "move", "move_id": "seismictoss", "targets": [-2, 1, 2]}
    template = {"slots": [{"slot": 0, "options": [heal, toss, quake]}, {"slot": 1, "options": [help_ally, pulse, split]}]}
    first, second = actions.with_live_targets(template, {})["slots"]
    assert first["options"] == [heal, {**toss, "targets": [1, 2]}, quake]
    assert second["options"] == [help_ally, pulse, {**split, "targets": [1]}]

    # One slot can use a legally offered empty target. The other needs the shared reserve to avoid its partner.
    hit = {"type": "move", "move_id": "closecombat", "category": "PHYSICAL",
           "target_options": [{"target": -1, "side": "ally"}]}
    template = {"slots": [{"slot": 0, "options": [{**toss, "targets": [2]}, reserve]},
                          {"slot": 1, "options": [hit, reserve]}]}
    filtered = actions.with_live_targets(template, {"opponent_active_pokemon": [{"species": "Rillaboom"}, None]})
    plan = actions.fallback_turn(filtered)
    assert plan["slot_0"]["target"] == 2 and plan["slot_1"] == reserve
    # If a template genuinely offers a single mandatory target, the worker must submit that target.
    mandatory = {"slots": [{"slot": 0, "options": [{"type": "pass"}]}, {"slot": 1, "options": [hit]}]}
    assert actions.fallback_turn(actions.with_live_targets(mandatory, {}))["slot_1"]["target"] == -1


@pytest.mark.parametrize("provider", [True, False])
def test_spent_fake_out_is_removed_from_fallbacks_but_kept_in_the_raw_template(policy, monkeypatch, provider):
    monkeypatch.setattr(simsearch, "available", lambda: False)
    policy._turn_fallback.enabled = provider
    user = {"species": "Rillaboom", "current_hp_fraction": 1}
    obs = {"team": {"p1: Rillaboom": user}, "active_pokemon": [user, None], "clock": CLOCK,
           "protocol_log": ["|turn|5", "|cant|p1a: Rillaboom|flinch", "|upkeep", "|turn|6"]}
    opener = {"type": "move", "move_id": "fakeout", "targets": [1, 2]}
    other = {"type": "move", "move_id": "woodhammer", "targets": [1, 2]}
    template = {"type": "doubles_turn", "slots": [
        {"slot": 0, "options": [opener, other]}, {"slot": 1, "options": [{"type": "pass"}]},
    ]}
    post = Mock(return_value=response("0/0"))
    monkeypatch.setattr(llm_client.httpx, "post", post)
    action = policy.choose_action(state(obs, template), CTX)
    assert action["slot_0"]["move_id"] == "woodhammer"
    if provider:
        payload = json.loads(post.call_args.kwargs["json"]["input"])
        assert payload["action_template"] == template
        assert all(move["move_id"] == "woodhammer" for move in payload["slot_menu"][0])
    else:
        post.assert_not_called()
    template["slots"][0]["options"] = [opener]
    assert policy.choose_action(state(obs, template), CTX)["slot_0"]["move_id"] == "fakeout"


@pytest.mark.parametrize("failure,reason", [
    ("unavailable", "unavailable"), ("board", "state_unavailable"), ("crashed", "search_error"),
    ("empty", "no_legal_plan"), ("offline", "no_result"), ("unusable_plan", "no_legal_plan"),
])
def test_every_search_failure_asks_for_a_legal_action(policy, monkeypatch, failure, reason):
    engine = Mock(usable=failure != "unavailable")
    monkeypatch.setattr(policy, "_sim", engine)
    monkeypatch.setattr(simsearch, "build_state", lambda *args, **kwargs: None if failure == "board" else {})
    engine.search.return_value = {"offline": None, "unusable_plan": {"ranked": [{"slots": []}]}}.get(failure, {"ranked": []})
    if failure == "crashed":
        engine.search.side_effect = RuntimeError("simulation interrupted")
    post = Mock(return_value=response("0/0"))
    monkeypatch.setattr(llm_client.httpx, "post", post)
    obs = {"clock": CLOCK, "active_pokemon": [{"species": "Indeedee-F"}, None],
           "opponent_active_pokemon": [None, {"species": "Slowbro"}]}
    action = policy.choose_action(state(obs, two_slots()), CTX)
    assert action["slot_0"] == {"type": "move", "move_id": "psychic", "target": 2}
    ev = evaluation()
    assert ev["source"] == "llm_fallback" and ev["simulator_status"] == reason and ev["turn_llm"]["status"] == "used"
    menu = json.loads(post.call_args.kwargs["json"]["input"])
    assert menu["action_template"] == two_slots()
    assert menu["slot_menu"] == [[action["slot_0"]], [{"type": "pass"}]]


@pytest.mark.parametrize("failure,status", [
    ("timeout","timeout"), ("invalid_choice","invalid_choice"), ("missing_key","missing_key"),
    ("short_clock","insufficient_time"), ("disabled","disabled"),
])
def test_provider_failure_or_expired_budget_still_yields_a_legal_move(policy, monkeypatch, failure, status):
    engine = Mock(usable=False)
    monkeypatch.setattr(policy, "_sim", engine)
    post = Mock(return_value=response("42/88"))
    if failure == "timeout":
        post.side_effect = httpx.ReadTimeout("offline")
    if failure == "missing_key":
        monkeypatch.delenv("OPENAI_API_KEY")
    if failure == "disabled":
        policy._turn_fallback.enabled = False
    monkeypatch.setattr(llm_client.httpx, "post", post)
    obs = {"clock": {"decision_seconds_left": 50 if failure != "short_clock" else 4}}
    plan = policy.choose_action(state(obs, two_slots()), CTX)
    assert plan["slot_0"]["move_id"] == "psychic" and plan["slot_1"] == {"type": "pass"}
    assert evaluation()["turn_llm"]["status"] == status
    assert evaluation()["source"] in {"legal_fallback", "battle_heuristic"}
    assert post.call_count == int(failure in ("timeout", "invalid_choice"))


def test_switch_menu_fills_exactly_the_slots_with_distinct_reserves():
    def menu(reserves):
        return {"slots": [{"slot": s, "force_switch": True,
                           "options": [{"type": "switch", "species": x} for x in reserves] + [{"type": "pass"}]}
                          for s in [1, 0]]}
    slots, pairs = turn_llm.turn_menu(menu(["Slowbro"]), [True, True])
    assert set(pairs) == {"0/1", "1/0"}
    assert {tuple(p["type"] for p in pair) for pair in pairs.values()} == {("pass", "switch"), ("switch", "pass")}
    _, pairs = turn_llm.turn_menu(menu(["Slowbro", "Gengar"]), [True, True])
    assert set(pairs) == {"0/1", "1/0"}
    assert all(left["species"] != right["species"] for left, right in pairs.values())


@pytest.mark.parametrize("search_seconds,provider_calls", [(12, 1), (46, 0)])
def test_fallback_only_spends_time_remaining_after_search(policy, monkeypatch, search_seconds, provider_calls):
    from agent.pokemon import policy as policy_module

    clock = [1000.0]
    monkeypatch.setattr(policy_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(turn_llm, "monotonic", lambda: clock[0])
    monkeypatch.setattr(simsearch, "build_state", lambda *args, **kwargs: {})
    engine = Mock(usable=True)
    def fail_after_thinking(*args, **kwargs):
        clock[0] += search_seconds
        return None
    engine.search.side_effect = fail_after_thinking
    monkeypatch.setattr(policy, "_sim", engine)
    post = Mock(return_value=response("0/0"))
    monkeypatch.setattr(llm_client.httpx, "post", post)
    policy.choose_action(state({"clock": CLOCK}, two_slots()), CTX)
    assert post.call_count == provider_calls
    if provider_calls:
        assert post.call_args.kwargs["timeout"] == 47 - search_seconds
    else:
        assert evaluation()["turn_llm"]["status"] == "insufficient_time"


def test_midbattle_join_keeps_observed_and_unconfirmed_sets_separate(policy, monkeypatch):
    engine = Mock(usable=False)
    monkeypatch.setattr(policy, "_sim", engine)
    post = Mock(return_value=response("0/0"))
    monkeypatch.setattr(llm_client.httpx, "post", post)
    obs = {"clock": CLOCK, "protocol_log": ["|poke|p2|Pelipper, L50", "|turn|3"],
           "team": {"p1: Garchomp": {"species": "garchomp"}}, "turn": 3}
    policy.choose_action(state(obs, two_slots()), CTX)
    data = json.loads(post.call_args.kwargs["json"]["input"])
    assert data["team_preview"] == {} and data["public_draft"]["cards"] == []
    assert {m["species"] for m in data["public_draft"]["unconfirmed_catalog_sets"]} == {"Pelipper", "Garchomp"}


@pytest.mark.skipif(not simsearch.available(), reason="Requires the starter's local simulator")
def test_a_repaired_engine_can_search_again_after_three_failed_starts(monkeypatch):
    engine = simsearch.Engine()
    real_start = engine._start
    attempts = 0
    def start():
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            raise OSError("simulated unavailable worker")
        real_start()
    monkeypatch.setattr(engine, "_start", start)
    mon = {"set": {"species": "Eevee", "moves": ["Tackle"]}, "hpFrac": 1}
    board = {"sides": [{"mons": [mon, mon]}, {"mons": [mon, mon]}]}
    try:
        for _ in range(3):
            assert engine.search(board, 250) is None
        result = engine.search(board, 500, {"depth": 1})
        assert attempts == 4 and result["ranked"] and result["rollouts"] > 0
    finally:
        engine.close()
