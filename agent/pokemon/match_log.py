"""Local JSON Lines records for a single Pokémon seat."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from typing import TextIO

from altruagent import DecisionContext, GameState, LegalAction
from altruagent.worker import game_outcome, game_score

from . import actions, observation

LOG_DIR = Path(__file__).resolve().parents[2] / "logs" / "pokemon"
logger = logging.getLogger(__name__)

# Game observations and action templates are separate from transport and seat credentials.
_GAME_FIELDS = (
    "phase", "turn", "clock", "decision_deadline_at", "battle_tag", "is_doubles", "force_switch",
    "pick_number", "picks_remaining", "current_seat", "first_drafter", "draft_complete",
    "available_card_ids", "available_cards", "picks", "rosters", "your_roster", "opponent_roster",
    "team", "opponent_team", "active_pokemon", "opponent_active_pokemon",
    "available_moves", "available_switches", "side_conditions", "opponent_side_conditions",
    "weather", "terrain", "fields", "field", "trick_room", "battle_log", "protocol_log",
)


def _file_id(value: str) -> str:
    if re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", value):
        return value
    return "id-" + hashlib.sha256(value.encode()).hexdigest()


def _snapshot(obs: dict) -> dict:
    return {key: obs[key] for key in _GAME_FIELDS if key in obs}


class MatchLog:
    def __init__(self) -> None:
        self._stream: TextIO | None = None
        self._part = 0
        self._decision = 0
        self._warned = False

    def _warn(self, exc: Exception) -> None:
        if not self._warned:
            logger.warning("Could not write the local Pokémon match log (%s)", exc)
            self._warned = True

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.close()
            except OSError as exc:
                self._warn(exc)

    def _write(self, context: DecisionContext, event: str, **fields) -> None:
        try:
            session = getattr(context, "session_id", None)
            match = getattr(context, "match_id", None) or session
            if not match:
                return
            position = getattr(context, "seat_position", None)
            player = position + 1 if isinstance(position, int) and position >= 0 else None
            agent_id = getattr(context, "agent_id", None)
            seat_id = getattr(context, "seat_id", None)
            if self._stream is None:
                folder = LOG_DIR / _file_id(match)
                folder.mkdir(parents=True, exist_ok=True)
                seat = f"player-{player}" if player else "seat-" + _file_id(seat_id or agent_id or "unknown")
                # Reconnected workers keep earlier decisions and never share a writable file.
                for part in count(1):
                    suffix = "" if part == 1 else f"-part-{part}"
                    try:
                        self._stream = (folder / f"{seat}{suffix}.jsonl").open("x", encoding="utf-8")
                    except FileExistsError:
                        continue
                    self._part = part
                    break
            row = {
                "schema_version": 1, "event": event,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "match_id": match, "session_id": session, "player": player, "seat_id": seat_id,
                "agent_id": agent_id, "tournament_id": getattr(context, "tournament_id", None),
                "part": self._part, **fields,
            }
            self._stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            self._stream.flush()
        except (OSError, TypeError, ValueError, RecursionError) as exc:
            self._warn(exc)
            self.close()

    def decision(
        self, state: GameState, context: DecisionContext, obs: dict,
        chosen: LegalAction | dict, evaluation: dict, elapsed_ms: float,
        *, simulator_calls: list[dict] | None = None,
    ) -> None:
        self._decision += 1
        legal = state.legal_actions or []
        action = {"action_id": chosen.action_id} if isinstance(chosen, LegalAction) else chosen
        self._write(
            context, "decision", decision_index=self._decision, state_version=getattr(state, "state_version", None),
            phase=observation.phase_of(state, obs), turn=observation.turn(obs),
            elapsed_ms=round(elapsed_ms, 2), evaluation=evaluation, action=action,
            legal_actions=[entry.action_id for entry in legal],
            template=actions.template_of(legal[0]) if legal else {},
            observation=_snapshot(obs), simulator_calls=simulator_calls or [],
        )

    def action_result(self, result: dict, context: DecisionContext) -> None:
        if self._decision:
            reply = {
                key: result[key] for key in ("accepted", "error", "state_version", "status", "is_terminal")
                if key in result
            }
            state = result.get("state")
            post = state.get("observation") if isinstance(state, dict) else None
            if isinstance(post, dict):
                # The last battle events can arrive in the submission reply before a terminal placeholder.
                reply.update({key: post[key] for key in ("turn", "protocol_log", "battle_log") if key in post})
            self._write(context, "action_result", decision_index=self._decision, response=reply)

    def finish(self, state: GameState, context: DecisionContext) -> None:
        result = state.final_result or {}
        obs = observation.observation_of(state)
        self._write(
            context, "match_end", state_version=state.state_version, turn=observation.turn(obs),
            outcome=game_outcome(state, context.agent_id), score=game_score(state, context.agent_id),
            winner_agent_id=result.get("winner_agent_id"), returns=state.returns,
            status=state.status, termination_reason=state.termination_reason, failure_reason=result.get("failure_reason"),
            observation=_snapshot(obs),
        )
        self.close()
