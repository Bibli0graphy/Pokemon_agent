"""Exercise the default contestant factory with the SDK and the starter's own simulator."""

import json
from datetime import datetime, timedelta, timezone
from math import exp
from unittest.mock import Mock

import pytest

from agent.pokemon import battle, budget, dex, lineup, lineup_llm, llm_client, match_log, pool, simsearch
from agent.pokemon.damage import parse_card
from altruagent import DecisionContext, GameState, run_game
from altruagent.agent_loader import DEFAULT_AGENT_SPEC, load_agent_factory

GAME = "pokemon_vgc_doubles_draft"
CTX = DecisionContext(session_id="offline", tournament_id=None, game_type=GAME, agent_id="me")
OURS = ["Flutter Mane", "Incineroar", "Pelipper", "Rillaboom", "Garchomp", "Amoonguss"]
FOES = ["Iron Hands", "Dragonite", "Gholdengo", "Cresselia", "Kingambit", "Torkoal"]


def state(obs, actions, *, version=1, terminal=False):
    return GameState.from_mcp_state({
        "session_id": CTX.session_id, "game_type": GAME, "state_version": version,
        "status": "completed" if terminal else "in_progress",
        "phase": "moving", "is_current_actor": not terminal, "is_terminal": terminal,
        "observation": obs, "legal_actions": {"actions": actions},
    })


def structured(template):
    return [{"action_id": template["type"], "input": {"action": template}}]


def preview(clock):
    obs = {
        "phase": "team_preview", "clock": clock,
        "your_roster": [{"species": name} for name in OURS],
        "opponent_roster": [{"species": name} for name in FOES],
    }
    return state(obs, structured({"type": "select_lineup", "roster": OURS}), version=2)


def assert_lineup(plan):
    assert plan["type"] == "select_lineup"
    assert len(set(plan["bring"])) == len(plan["bring"]) == 4
    assert len(set(plan["leads"])) == len(plan["leads"]) == 2
    assert set(plan["leads"]) <= set(plan["bring"]) <= set(OURS)


@pytest.mark.parametrize("move,bonus", [
    ("Spore", 3), ("spore", 3), ("Sleep Powder", 3), ("sleeppowder", 3), ("SLEEP_POWDER", 3),
    ("Rage Powder", 0), ("Hypnosis", 0),
])
def test_grass_preview_bonus_is_per_four_and_uses_the_opponents_move_id(move, bonus):
    def card(species, moves):
        return parse_card({"species": species, "moves": moves})
    foes = [card("Amoonguss", [move]), card("Venusaur", [move])]
    control = [card("Amoonguss", ["Splash"]), card("Venusaur", ["Splash"])]
    core = [card("Smeargle", ["Spore"]), card("Pelipper", []), card("Cresselia", [])]
    for four, expected in [
        ([*core, card("Incineroar", [])], 0),
        ([*core, card("Rillaboom", [])], bonus),
        ([*core[:2], card("Rillaboom", []), card("Whimsicott", [])], bonus),
    ]:
        assert lineup.lineup_score(four, foes) - lineup.lineup_score(four, control) == pytest.approx(expected)


def test_engine_and_fallback_rank_the_same_four_with_platform_powder_names():
    grass_team = ["Chien-Pao", "Flutter Mane", "Tornadus", "Thundurus", "Indeedee-F", "Rillaboom"]
    powder_team = ["Amoonguss", "Iron Treads", "Urshifu", "Incineroar", "Sableye", "Iron Hands"]
    def rankings(powder):
        cards = [{"species": species, "moves": [powder if species == "Amoonguss" else "Tackle"]}
                 for species in grass_team + powder_team]
        grass = [{"species": name} for name in grass_team]
        foes = [{"species": name} for name in powder_team]
        obs = {"your_roster": grass, "opponent_roster": foes}
        template = {"roster": grass_team}
        ours, _ = lineup.engine_lineups(template, obs, pool_cards=cards)
        fallback = lineup.generate_candidate_lineups(template, obs, pool_cards=cards, max_candidates=15)
        assert [a["bring"] for a, _ in ours[::2]] == [a["bring"] for a, _, _ in fallback[:6]]
        _, predicted = lineup.engine_lineups({"roster": powder_team}, {"your_roster": foes, "opponent_roster": grass},
                                             pool_cards=cards, max_theirs=15)
        return {frozenset(names): w for names, w in predicted}, [score for _, score, _ in fallback]
    named, scores = rankings("Spore")
    assert rankings("spore") == (named, scores)
    control, _ = rankings("Hypnosis")
    with_grass = next(four for four in named if "Rillaboom" in four)
    without = next(four for four in named if "Rillaboom" not in four)
    # Weights use exp(score / 4). A single bonus changes these odds by exp(3 / 4).
    odds_change = (named[with_grass] / named[without]) / (control[with_grass] / control[without])
    assert odds_change == pytest.approx(exp(3 / 4))


@pytest.fixture
def agent(monkeypatch, tmp_path):
    monkeypatch.setenv("POKEMON_LINEUP_LLM_ENABLED", "false")
    monkeypatch.setattr(pool, "CACHE_PATH", tmp_path / "cards.sqlite3")
    monkeypatch.setattr(match_log, "LOG_DIR", tmp_path / "logs")
    policy = load_agent_factory(DEFAULT_AGENT_SPEC)()
    yield policy
    policy.close()


@pytest.mark.parametrize("first_two", [
    ["fluttermane", "incineroar"],
    ["incineroar", "fluttermane"],
])
def test_second_lead_pair_changes_a_partner_in_either_roster_order(agent, first_two):
    roster = [*first_two, "garchomp", "indeedeef"]
    obs = {
        "your_roster": [{"species": name} for name in roster],
        "opponent_roster": [{"species": name} for name in ("greattusk", "gholdengo", "rillaboom", "whimsicott")],
    }
    ours, _ = lineup.engine_lineups({"type": "select_lineup", "roster": roster}, obs, pool_cards=agent._cards.cards())
    (primary, _), (alternate, _) = ours
    assert primary["leads"] == ["incineroar", "fluttermane"]
    assert alternate["leads"] == [first_two[0], "garchomp"]
    for plan, simulator_order in ours:
        assert plan["bring"] == roster
        bench = [name for name in roster if name not in plan["leads"]]
        assert [dex.to_id(name) for name in simulator_order] == plan["leads"] + bench


def test_default_agent_plays_all_phases_through_the_sdk(agent):
    weak = {"card_id": "weak", "species": "Caterpie", "moves": ["Tackle"]}
    strong = {"card_id": "strong", "species": "Flutter Mane", "moves": ["Moonblast", "Shadow Ball"]}
    draft = state({"phase": "draft", "available_cards": [weak, strong]},
                  [{"action_id": "draft_pick:" + c["card_id"]} for c in [weak, strong]])
    board = {"phase": "moving", "turn": 1, "force_switch": [False, False],
             "active_pokemon": [{"species": "Flutter Mane"}, {"species": "Incineroar"}],
             "opponent_active_pokemon": [{"species": "Hydreigon"}, {"species": "Dragonite"}]}
    turn = {"type": "doubles_turn", "slots": [
        {"slot": 0, "options": [{"type": "move", "move_id": m, "targets": [1]} for m in ("splash", "moonblast")]},
        {"slot": 1, "options": [{"type": "move", "move_id": "protect", "targets": [0]}]},
    ]}
    switch = {"type": "switch", "species": "Pelipper"}
    forced = {"type": "doubles_turn", "slots": [
        {"slot": 0, "options": [switch, {"type": "pass"}]}, {"slot": 1, "options": [switch]},
    ]}
    game = Mock()
    game.get_state.side_effect = [
        draft, preview({"decision_seconds_left": 0}), state(board, structured(turn), version=3),
        state({"force_switch": [True, True]}, structured(forced), version=4),
        state({}, [], version=5, terminal=True),
    ]
    game.play_action.return_value = {}
    game.get_result.return_value = {"is_terminal": True, "status": "completed"}
    assert run_game(game, CTX, agent).is_terminal
    pick, team, action, replacement = [call.kwargs for call in game.play_action.call_args_list]
    assert pick["action_id"] == "draft_pick:strong"
    assert_lineup(team["action"])
    assert action["action"]["slot_0"] == {"type": "move", "move_id": "moonblast", "target": 1}
    assert action["action"]["slot_1"]["move_id"] == "protect"
    assert replacement["action"] == {"type": "doubles_turn", "slot_0": {"type": "pass"}, "slot_1": switch}
    assert agent._memory.fake_out_ok("Incineroar", 1)
    records = [json.loads(line) for line in (match_log.LOG_DIR / "offline" / "seat-me.jsonl").read_text().splitlines()]
    decisions = [r for r in records if r["event"] == "decision"]
    assert [r["evaluation"]["source"] for r in decisions] == [
        "draft_score", "lineup_heuristic", "battle_heuristic", "legal_fallback"
    ]
    assert decisions[3]["observation"]["force_switch"] == [True, True]
    assert decisions[2]["action"] == action["action"] and decisions[2]["template"] == turn
    assert records[-1]["event"] == "match_end"


@pytest.mark.skipif(not simsearch.available(), reason="Requires Node and npm ci in the starter root")
def test_real_search_and_preview_use_the_local_engine(agent, monkeypatch):
    monkeypatch.setenv("POKEMON_REBUILD_LLM_ENABLED", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    ask = Mock(side_effect=AssertionError("Unexpected model request"))
    monkeypatch.setattr(llm_client, "request_json", ask)
    cards = {c["species"]: c for c in agent._cards.cards()}
    clock = {"decision_seconds_left": 50, "bank_seconds_left": 400}
    real_lineups = agent._sim.lineups
    real_search = agent._sim.search
    results = {}

    def lineups(request, ms):
        assert ms == 25_000
        # Keep the integration test short while exercising real Showdown battles.
        results["preview"] = real_lineups({**request, "depth": 2, "rolls": 1}, 1200)
        return results["preview"]

    def search(request, ms, **review_options):
        assert ms == 8000
        results["turn"] = real_search(request, 1200, {"depth": 2, "maxOurs": 4, "maxTheirs": 2}, **review_options)
        return results["turn"]

    monkeypatch.setattr(agent._sim, "lineups", lineups)
    monkeypatch.setattr(agent._sim, "search", search)
    assert_lineup(agent.choose_action(preview(clock), CTX))
    assert results["preview"]["rollouts"] > 0

    def team(names, side):
        return {f"{side}: {name}": {"species": name, "item": cards[name]["item"], "current_hp_fraction": 1.0,
                                    "active": i < 2} for i, name in enumerate(names[:4])}

    ours, foes = team(OURS, "p2"), team(FOES[:2], "p1")
    ours["p2: Flutter Mane"]["current_hp_fraction"] = 0.5
    switches = [{"type": "switch", "species": name} for name in OURS[2:4]]
    obs = {"phase": "moving", "turn": 1, "clock": clock, "team": ours, "opponent_team": foes,
           "active_pokemon": list(ours.values())[:2], "opponent_active_pokemon": list(foes.values())[:2],
           "available_switches": [switches, switches], "force_switch": [False, False],
           "protocol_log": [f"|poke|p1|{name}, L50" for name in FOES]}
    slots = []
    for i, name in enumerate(OURS[:2]):
        moves = []
        for move in cards[name]["moves"]:
            target = dex.move(move)["target"]
            targets = [1, 2] if target == "normal" else [0]
            moves.append({"type": "move", "move_id": dex.to_id(move), "targets": targets})
        slots.append({"slot": i, "options": moves + switches})
    template = {"type": "doubles_turn", "slots": slots}
    answer = agent.choose_action(state(obs, structured(template)), CTX)
    assert results["turn"]["rollouts"] > 0
    mapped = [simsearch.to_action(r, template) for r in results["turn"]["ranked"][:3]]
    assert answer == next(plan for plan in mapped if plan is not None)
    records = [json.loads(line) for line in (match_log.LOG_DIR / "offline" / "seat-me.jsonl").read_text().splitlines()]
    assert all(r["evaluation"]["source"] == "simulator" and r["evaluation"]["rollouts"] > 0 for r in records)
    preview_call, = records[0]["simulator_calls"]
    assert preview_call["status"] == "completed" and preview_call["battle"] is None
    preview_input = preview_call["input"]
    assert preview_input["cmd"] == "lineups"
    assert (preview_input["req"]["ms"], preview_input["req"]["depth"], preview_input["req"]["rolls"]) == (1200, 2, 1)
    assert len(preview_input["req"]["ours"]) == 12
    assert sum(op["w"] for op in preview_input["req"]["theirs"]) == pytest.approx(1)

    turn_call, = records[1]["simulator_calls"]
    assert records[1]["evaluation"]["rebuild_audit"]["llm_status"] == "disabled"
    assert turn_call["review_commands"][-1]["cmd"] == "run"
    ask.assert_not_called()
    assert turn_call["status"] == "completed" and records[1]["observation"]["team"] == ours
    wire = turn_call["input"]
    assert wire["cmd"] == "search" and wire["id"] == preview_input["id"] + 1
    assert wire["budget_ms"] == 1200 and wire["opts"] == {"depth": 2, "maxOurs": 4, "maxTheirs": 2}
    board = wire["state"]
    assert board["rootOptions"] == {str(s["slot"]): s["options"] for s in slots}
    assert board["sides"][0]["mons"][0]["key"] == "p2: Flutter Mane"
    assert [m["rosterSource"] for m in board["sides"][1]["mons"]] == ["observation"] * 2 + ["preview_guess"] * 2
    hypotheses = board["opponentBenches"]
    observed = [m["species"] for m in board["sides"][1]["mons"][:2]]
    logged = records[1]["evaluation"]["opponent_benches"]
    assert [s["team"] for s in logged] == [observed + [m["species"] for m in h["reserves"]] for h in hypotheses]
    assert sum(s["weight"] for s in logged) == pytest.approx(1)
    assert all(s["rollouts"] >= s["chosen_action_samples"] > 0 for s in logged)

    root = turn_call["battle"]
    native = root["state"]
    assert native["turn"] == obs["turn"] and native["requestState"] == "move"
    assert native["sides"][0]["id"] == "p1" and not root["resampled_orders"]
    lead = native["sides"][0]["pokemon"][0]
    assert lead["set"]["species"] == "Flutter Mane" and lead["hp"] == (lead["maxhp"] + 1) // 2
    assert {m["id"] for m in lead["moveSlots"]} == {m["id"] for m in root["requests"][0]["active"][0]["moves"]}
    assert root["requests"][1]["side"]["pokemon"][0]["details"].startswith("Iron Hands")

    agent.choose_action(state({"phase": "draft"}, [{"action_id": "draft_pick:one"}]), CTX)
    last = (match_log.LOG_DIR / "offline" / "seat-me.jsonl").read_text().splitlines()[-1]
    assert json.loads(last)["simulator_calls"] == []


@pytest.mark.skipif(not simsearch.available(), reason="Requires the starter's local simulator")
def test_preview_expands_only_opposing_leads_and_simulates_every_matchup(agent, monkeypatch):
    monkeypatch.setenv("POKEMON_LINEUP_LLM_ENABLED", "true")
    monkeypatch.setenv("POKEMON_REBUILD_LLM_ENABLED", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    agent._lead_predictor = lineup_llm.LeadPredictor()
    ask = Mock(return_value=("completed", {f"G{i}": "CD" for i in range(1, 7)}))
    monkeypatch.setattr(llm_client, "request_json", ask)
    real_engine = agent._sim.lineups

    def simulate(request, milliseconds):
        assert milliseconds == 25_000
        assert len(request["ours"]) == len(request["theirs"]) == 12
        return real_engine({**request, "rolls": 1, "depth": 2}, 10_000)

    monkeypatch.setattr(agent._sim, "lineups", simulate)
    team = agent.choose_action(preview({"decision_seconds_left": 85, "bank_seconds_left": 420}), CTX)
    assert_lineup(team)
    ask.assert_called_once()
    assert ask.call_args.args[0]["text"]["format"]["name"] == "opponent_leads"
    record = json.loads((match_log.LOG_DIR / "offline" / "seat-me.jsonl").read_text())
    evaluation = record["evaluation"]
    report = evaluation["lineup_llm"]
    assert evaluation["source"] == "simulator" and evaluation["rollouts"] == 144
    assert report["covered_matchups"] == report["expected_matchups"] == 144
    assert report["status"] == "used" and report["alternatives"] == 6 and report["openings"] == 12
    assert sum(group["group_weight"] for group in report["groups"]) == pytest.approx(1)


def test_failed_prediction_uses_the_same_simulator_request_and_action_as_disabled(agent, monkeypatch):
    clock = {"decision_seconds_left": 85, "bank_seconds_left": 420}
    monkeypatch.setattr(simsearch, "available", lambda: True)
    simulation = Mock(return_value={"rollouts": 72, "coveredMatchups": 72, "values": [i / 20 for i in range(12)],
                                    "worst": [0] * 12, "worstOpening": [0] * 12, "lowerQuarter": [0] * 12})
    monkeypatch.setattr(agent._sim, "lineups", simulation)
    ask = Mock(return_value=("http_401", {}))
    monkeypatch.setattr(llm_client, "request_json", ask)
    original = agent.choose_action(preview(clock), CTX)
    ask.assert_not_called()
    monkeypatch.setenv("POKEMON_LINEUP_LLM_ENABLED", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    agent._lead_predictor = lineup_llm.LeadPredictor()
    assert agent.choose_action(preview(clock), CTX) == original
    ask.assert_called_once()
    first, second = simulation.call_args_list
    assert first == second and first.args[1] == 25_000 and len(first.args[0]["theirs"]) == 6
    records = [json.loads(row)["evaluation"] for row in (match_log.LOG_DIR / "offline" / "seat-me.jsonl").read_text().splitlines()]
    assert all(record["source"] == "simulator" for record in records)
    assert [record["lineup_llm"]["status"] for record in records] == ["disabled", "http_401"]


def test_preview_ranks_and_logs_the_active_opening_risk(agent, monkeypatch):
    from agent.pokemon.policy import PREVIEW_RISK_METRIC

    monkeypatch.setattr(simsearch, "available", lambda: True)
    game = preview({"decision_seconds_left": 85, "bank_seconds_left": 420})
    teams, _ = lineup.engine_lineups({"roster": OURS}, game.raw["observation"], pool_cards=agent._cards.cards())
    result = {
        "rollouts": 72, "coveredMatchups": 72, "values": [0.8, 0.75, 0.76] + [0] * 9,
        "worst": [0] * 12, "worstOpening": [0.05, 0.55, 0.2] + [0] * 9,
        "lowerQuarter": [0.1, 0.55, 0.7] + [0] * 9,
    }
    monkeypatch.setattr(agent._sim, "lineups", Mock(return_value=result))
    # Pure mean, the hardest opening and the lower quarter each select a different team.
    winner = {"worstOpening": 1, "lowerQuarter": 2}[PREVIEW_RISK_METRIC]
    assert agent.choose_action(game, CTX) == teams[winner][0]
    log = json.loads((match_log.LOG_DIR / "offline" / "seat-me.jsonl").read_text())["evaluation"]
    assert log["risk_metric"] == PREVIEW_RISK_METRIC
    assert log["risk_value"] == result[PREVIEW_RISK_METRIC][winner]
    assert log["mean_value"] == result["values"][winner] and log["worst_value"] == 0


@pytest.mark.parametrize(("prediction", "matchups"), [("true", 144), ("false", 72)])
def test_partial_simulation_grid_is_not_used_to_compare_unequal_opponents(agent, monkeypatch, prediction, matchups):
    monkeypatch.setenv("POKEMON_LINEUP_LLM_ENABLED", prediction)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    agent._lead_predictor = lineup_llm.LeadPredictor()
    monkeypatch.setattr(simsearch, "available", lambda: True)
    monkeypatch.setattr(llm_client, "request_json", Mock(return_value=("completed", {f"G{i}": "AC" for i in range(1, 7)})))
    monkeypatch.setattr(agent._sim, "lineups", Mock(return_value={"rollouts": matchups - 1, "coveredMatchups": matchups - 1}))
    assert_lineup(agent.choose_action(preview({"decision_seconds_left": 85, "bank_seconds_left": 420}), CTX))
    record = json.loads((match_log.LOG_DIR / "offline" / "seat-me.jsonl").read_text())["evaluation"]
    assert record["source"] == "lineup_heuristic"
    assert record["lineup_llm"]["status"] == "incomplete_simulation"


def test_clockless_preview_after_draft_calls_predictor_and_simulator(agent, monkeypatch):
    draft = state({"phase": "draft"}, [{"action_id": "draft_pick:one"}])
    agent.choose_action(draft, CTX)
    monkeypatch.setenv("POKEMON_LINEUP_LLM_ENABLED", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    agent._lead_predictor = lineup_llm.LeadPredictor()
    ask = Mock(return_value=("completed", {f"G{i}": "CD" for i in range(1, 7)}))
    monkeypatch.setattr(llm_client, "request_json", ask)
    monkeypatch.setattr(simsearch, "available", lambda: True)
    simulate = Mock(return_value={"rollouts": 144, "coveredMatchups": 144, "values": [0.5] * 12, "worst": [0] * 12,
                                  "worstOpening": [0] * 12, "lowerQuarter": [0] * 12})
    monkeypatch.setattr(agent._sim, "lineups", simulate)
    game = preview({})
    del game.raw["observation"]["clock"]
    assert_lineup(agent.choose_action(game, CTX))
    ask.assert_called_once()
    request, milliseconds = simulate.call_args.args
    assert len(request["ours"]) * len(request["theirs"]) == 144 and milliseconds == 25_000
    rows = (match_log.LOG_DIR / "offline" / "seat-me.jsonl").read_text().splitlines()
    evaluation = json.loads(rows[-1])["evaluation"]
    assert evaluation["preview_clock"]["source"] == "last_draft"
    assert 75 < evaluation["preview_clock"]["budget_seconds"] <= 82
    assert evaluation["source"] == "simulator" and evaluation["lineup_llm"]["status"] == "used"


def test_clockless_preview_retries_and_real_deadlines_bound_the_budget():
    clock = budget.PreviewClock(last_draft_at=100)
    assert clock.finish_by({}, {}, 120, 121) == (182, "last_draft")
    assert clock.finish_by({}, {}, 180, 181) == (182, "last_draft")
    expired = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
    deadline, source = clock.finish_by({"clock": {"decision_seconds_left": 85}}, {"decision_deadline_at": expired}, 180, 181)
    assert deadline < 180 and source == "decision_deadline_at"
    assert clock.finish_by({}, {}, 182, 182) == (deadline, "previous_clock")
    cold = budget.PreviewClock()
    assert cold.finish_by({"decision_deadline_at": "invalid"}, {}, 10, 10) == (19, "unclocked_join")
    assert cold.finish_by({}, {}, 18, 18) == (19, "unclocked_join")
    assert cold.finish_by({}, {"clock": {"decision_seconds_left": 85, "bank_seconds_left": 10}}, 18, 18) == (20, "bank")
    assert cold.finish_by({}, {}, 20, 20) == (20, "bank")
    assert budget.PreviewClock().finish_by({"clock": {"decision_seconds_left": 0}}, {}, 10, 10) == (7, "clock")


def test_clockless_preview_honors_the_same_seats_earlier_clock(agent, monkeypatch):
    agent.on_action_result({"state": {"observation": {"phase": "team_preview", "clock": {"decision_seconds_left": 2}}}}, CTX)
    simulate = Mock()
    monkeypatch.setattr(agent._sim, "lineups", simulate)
    assert_lineup(agent.choose_action(preview({}), CTX))
    simulate.assert_not_called()
    row = json.loads((match_log.LOG_DIR / "offline" / "seat-me.jsonl").read_text())
    assert row["evaluation"]["preview_clock"] == {"source": "previous_clock", "budget_seconds": 0}
    assert row["evaluation"]["source"] == "lineup_heuristic"


@pytest.mark.parametrize("with_allies_in_observation", [True, False])
def test_fallback_uses_live_targets_and_preserves_the_logged_template(agent, monkeypatch, with_allies_in_observation):
    pass_slot = {"slot": 0, "board_position": -1, "active": None, "options": [{"type": "pass"}]}
    moves = [
        {"type": "move", "move_id": "helpinghand", "targets": [-1]},
        {"type": "move", "move_id": "psychic", "targets": [-1, 1, 2]},
        {"type": "move", "move_id": "dazzlinggleam", "targets": [0]},
    ]
    template = {"type": "doubles_turn", "slots": [pass_slot, {"slot": 1, "options": moves}]}
    obs = {"phase": "moving", "opponent_active_pokemon": [
        {"species": "Hatterene", "current_hp": 0}, {"species": "Cresselia"},
    ]}
    if with_allies_in_observation:
        obs["active_pokemon"] = [None, {"species": "Farigiraf"}]
    heuristic = Mock(return_value=None)
    monkeypatch.setattr(battle, "choose_turn", heuristic)
    answer = agent.choose_action(state(obs, structured(template)), CTX)
    assert heuristic.call_args.args[0]["slots"][1]["options"] == [{**moves[1], "targets": [2]}, moves[2]]
    assert answer["slot_1"] == {"type": "move", "move_id": "psychic", "target": 2}
    log_file, = (match_log.LOG_DIR / "offline").glob("*.jsonl")
    assert json.loads(log_file.read_text())["template"] == template


@pytest.mark.skipif(not simsearch.available(), reason="Requires Node and npm ci in the starter root")
def test_simulator_generates_moves_for_live_targets(agent):
    def mon(species, moves, hp=1):
        return {"set": {"species": species, "moves": moves}, "hpFrac": hp}

    def replies(moves, partner_hp):
        board = {"sides": [
            {"mons": [mon("Pikachu", ["Protect"], 0), mon("Farigiraf", ["Protect"])]},
            {"mons": [mon("Cresselia", moves), mon("Indeedee-F", ["Protect"], partner_hp)]},
        ]}
        result = agent._sim.search(board, 50, {"depth": 1, "foeK": 16, "maxTheirs": 32})
        return {r["choice"] for r in result["theirs"]}

    moves = ["Moonblast", "Helping Hand", "Protect", "Icy Wind"]
    assert replies(moves, 0) == {"move 1 2, pass", "move 3, pass", "move 4, pass"}
    assert "move 2 -2, move 1" in replies(moves, 1)
    # With only an ally move and no switch, the platform still requires the move and its target.
    assert replies(["Helping Hand"], 0) == {"move 1 -2, pass"}


def test_concurrent_seats_keep_their_own_sets_and_share_new_cards(tmp_path):
    path = tmp_path / "cards.sqlite3"
    first, second = pool.MatchCards(path), pool.MatchCards(path)
    a = {"card_id": "new-a", "species": "Oddish", "moves": ["Absorb"]}
    b = {"card_id": "new-b", "species": "Pikachu", "moves": ["Thunderbolt"]}
    first.observe({"available_cards": [{**a, "gender": "F"}],
                   "rosters": {"me": [{"card_id": "new-a", "species": "Oddish"}]}}, "me")
    second.observe({"available_cards": [b]}, "opponent")
    assert first.cards()[0] == {**a, "gender": "F", "_owner": "ours"}
    saved = {c["card_id"]: c for c in pool.MatchCards(path).cards()}
    assert saved["new-a"] == a and saved["new-b"] == b


def test_draft_scores_id_only_offers_against_its_local_card_sets(agent):
    weak = {"card_id": "a-test", "species": "Caterpie", "moves": ["Tackle"]}
    strong = {"card_id": "z-test", "species": "Flutter Mane", "moves": ["Moonblast"]}
    agent._cards.observe({"available_cards": [weak, strong]}, "me")
    ids = ["a-test", "vgc-chien-pao", "z-test"]
    legal = [{"action_id": "draft_pick:a-test"}, {"action_id": "draft_pick:z-test"}]
    assert agent.choose_action(state({"phase": "draft", "available_card_ids": ids}, legal), CTX).action_id == "draft_pick:z-test"
