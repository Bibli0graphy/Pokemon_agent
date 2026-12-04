import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock

import pytest

from agent.agent import create_agent
from agent.pokemon import match_log, pool, simsearch
from altruagent import DecisionContext, GameState, run_game
from altruagent.mcp_transport import MCPToolError
from altruagent.runner import DecisionError

GAME = "pokemon_vgc_doubles_draft"
CTX = DecisionContext("game-session", None, GAME, "selfplay", seat_position=0,
                      match_id="dashboard-match", seat_id="seat-A")
PRIVATE = "credential-marker-for-test"


@pytest.fixture
def log_dir(monkeypatch, tmp_path):
    folder = tmp_path / "logs" / "pokemon"
    monkeypatch.setattr(match_log, "LOG_DIR", folder)
    monkeypatch.setattr(pool, "CACHE_PATH", tmp_path / "cards.sqlite3")
    return folder


def game_state(terminal=False):
    return GameState.from_mcp_state({
        "session_id": CTX.session_id, "game_type": GAME, "state_version": 9 if terminal else 8,
        "phase": "moving", "status": "completed" if terminal else "in_progress",
        "is_current_actor": not terminal, "is_terminal": terminal, "access_token": PRIVATE,
        "observation": {"phase": "draft", "available_card_ids": ["vgc-flutter-mane"], "token": PRIVATE},
        "legal_actions": {"actions": [] if terminal else [{"action_id": "draft_pick:vgc-flutter-mane"}]},
    })


def play(context, score, *, terminal_only=False):
    agent = create_agent()
    game = Mock()
    terminal = game_state(terminal=True)
    terminal.raw["observation"] = {"phase": "finished", "turn": 13, "protocol_log": ["|turn|13", "|win|p1"]}
    game.get_state.return_value = terminal if terminal_only else game_state()
    game.play_action.return_value = {"accepted": True, "state": terminal.raw, "access_token": PRIVATE}
    game.get_result.return_value = {
        "status": "completed", "is_terminal": True, "your_return": score,
        "winner_agent_id": context.agent_id, "termination_reason": "completed", "access_token": PRIVATE,
    }
    try:
        return run_game(game, context, agent)
    finally:
        agent.close()


def read_rows(path):
    text = path.read_text(encoding="utf-8")
    assert PRIVATE not in text
    return [json.loads(line) for line in text.splitlines()]


def test_selfplay_seats_and_simultaneous_matches_stay_separate(log_dir):
    other_seat = replace(CTX, seat_position=1, seat_id="seat-B")
    other_match = replace(CTX, session_id="another-game", match_id="another-match")
    with ThreadPoolExecutor(3) as workers:
        finals = list(workers.map(play, [CTX, other_seat, other_match], [1.0, 0.0, 1.0]))
    assert all(final.is_terminal for final in finals)
    for context, score, outcome in [(CTX, 1, "won"), (other_seat, 0, "lost"), (other_match, 1, "won")]:
        player = context.seat_position + 1
        path = log_dir / context.match_id / f"player-{player}.jsonl"
        decision, receipt, final = read_rows(path)
        assert [r["event"] for r in (decision, receipt, final)] == ["decision", "action_result", "match_end"]
        assert all(r["player"] == player and r["match_id"] == context.match_id and r["part"] == 1
                   for r in (decision, receipt, final))
        assert decision["action"] == {"action_id": "draft_pick:vgc-flutter-mane"}
        assert decision["state_version"] == 8 and decision["elapsed_ms"] >= 0
        assert receipt["decision_index"] == decision["decision_index"] == 1
        assert receipt["response"]["accepted"] is True
        assert receipt["response"]["protocol_log"][-1] == "|win|p1"
        assert (final["score"], final["outcome"], final["termination_reason"]) == (score, outcome, "completed")
        assert final["turn"] == 13

    first = log_dir / CTX.match_id / "player-1.jsonl"
    before = first.read_bytes()
    play(CTX, 1.0, terminal_only=True)
    assert first.read_bytes() == before
    resumed, = read_rows(first.with_name("player-1-part-2.jsonl"))
    assert resumed["event"] == "match_end" and resumed["part"] == 2


def test_stale_retry_and_final_refusal_have_distinct_decisions(log_dir):
    game = Mock()
    game.get_state.return_value = game_state()
    game.play_action.side_effect = [
        MCPToolError(PRIVATE, status_code=None, error_code=code) for code in ("STALE_STATE", "INVALID_ACTION")
    ]
    agent = create_agent()
    try:
        with pytest.raises(DecisionError, match="invalid action"):
            run_game(game, CTX, agent)
        records = read_rows(log_dir / CTX.match_id / "player-1.jsonl")
        assert [r["event"] for r in records] == ["decision", "action_result"] * 2
        assert [r["decision_index"] for r in records] == [1, 1, 2, 2]
        assert [r["response"]["error"] for r in records[1::2]] == ["STALE_STATE", "INVALID_ACTION"]
    finally:
        agent.close()


def test_unwritable_log_does_not_interrupt_a_match(log_dir, caplog):
    log_dir.parent.mkdir()
    log_dir.write_text("existing file")
    assert play(CTX, 1.0).is_terminal
    assert log_dir.read_text() == "existing file"
    assert caplog.text.count("Could not write the local Pokémon match log") == 1


@pytest.mark.skipif(not simsearch.available(), reason="Requires the starter's local Node worker")
def test_search_timeout_keeps_a_snapshot_larger_than_the_pipe_read_buffer(tmp_path, monkeypatch):
    # Send a snapshot larger than the reader's buffer, then withhold the final result.
    (tmp_path / "server.js").write_text("""
const rl = require('node:readline').createInterface({input: process.stdin});
rl.on('line', line => {
  const req = JSON.parse(line);
  const battle = {state: {turn: req.state.turn}, padding: 'x'.repeat(100000)};
  process.stdout.write(JSON.stringify({id: req.id, event: 'battle_loaded', battle}) + '\\n');
});
""")
    monkeypatch.setattr(simsearch, "SIM_DIR", tmp_path)
    monkeypatch.setattr(simsearch, "ENGINE_GRACE_SECONDS", 1)
    calls = []
    engine = simsearch.Engine(record_call=calls.append)
    try:
        assert engine.search({"turn": 7}, 100) is None
        call, = calls
        assert call["status"] == "timeout" and call["error"]
        assert call["battle"]["state"] == {"turn": 7} and len(call["battle"]["padding"]) == 100000
    finally:
        engine.close()
