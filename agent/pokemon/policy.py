"""Per-match policy for the platform's Pokémon VGC doubles draft format."""

from __future__ import annotations

import logging
from pathlib import Path
from time import monotonic

from altruagent import DecisionContext, GameState, LegalAction

from . import actions, battle, budget, draft, learn, lineup, observation, pool, simsearch, threat
from .battle_review import BattleReview
from .lineup_llm import LeadPredictor, request_with_drafted_forms
from .match_log import MatchLog
from .turn_llm import TurnFallback

logger = logging.getLogger(__name__)
PREVIEW_SIM_SECONDS = 25.0
MIN_PREVIEW_SIM_SECONDS = 2.0
PREVIEW_RISK_METRIC = "lowerQuarter"


class PokemonAgent:
    def __init__(self, *, cache_path: Path | None = None) -> None:
        self._cards = pool.MatchCards(cache_path)
        self._memory = threat.Memory()
        # A later turn can still need the original target of this seat's last move.
        self._orders_by_turn: dict[int, dict[str, dict]] = {}
        self._simulator_calls: list[dict] = []
        self._sim = simsearch.Engine(record_call=self._simulator_calls.append)
        self._preview_clock = budget.PreviewClock()
        self._lead_predictor = LeadPredictor()
        self._turn_fallback = TurnFallback()
        self._review_evidence: dict = {}
        self._log = MatchLog()

    def close(self) -> None:
        self._sim.close()
        self._log.close()

    def choose_action(self, state: GameState, context: DecisionContext) -> LegalAction | dict:
        game = getattr(context, "game_type", None) or getattr(state, "game_name", None)
        if game and game != "pokemon_vgc_doubles_draft":
            return state.legal_actions[0]
        started = monotonic()
        obs = observation.observation_of(state)
        self._simulator_calls.clear()
        evaluation = {"source": "legal_fallback"}
        chosen = self._decide(state, context, obs, evaluation, started)
        if isinstance(chosen, dict) and chosen.get("type") == "select_lineup":
            self._turn_fallback.observe(obs)
            self._turn_fallback.preview = {
                "observation": obs, "our_lineup": chosen,
                "opponent_opening_hypotheses": evaluation.get("lineup_llm", {}).get("groups", []),
            }
        self._log.decision(
            state, context, obs, chosen, evaluation, (monotonic() - started) * 1000,
            simulator_calls=self._simulator_calls.copy(),
        )
        return chosen

    def on_action_result(self, result: dict, context: DecisionContext) -> None:
        self._log.action_result(result, context)
        if self._turn_fallback.our_choices:
            receipt = {k: result[k] for k in ("accepted", "error") if k in result}
            if receipt:
                latest = self._turn_fallback.our_choices[-1]
                latest["receipt"] = receipt
                rejected = receipt.get("accepted") is False or bool(receipt.get("error"))
                had_move = any(latest["action"].get(slot, {}).get("type") == "move" for slot in ("slot_0", "slot_1"))
                if rejected and had_move:
                    self._orders_by_turn.pop(latest["turn"], None)
        state = result.get("state")
        if isinstance(state, dict) and isinstance(state.get("observation"), dict):
            post = state["observation"]
            self._turn_fallback.observe(post)
            if (post.get("phase") or state.get("phase")) == "team_preview":
                received = monotonic()
                self._preview_clock.finish_by(post, state, received, received)
            if "rosters" in post or "picks" in post or "available_cards" in post:
                self._cards.observe(post, getattr(context, "agent_id", None))

    def on_game_end(self, state: GameState, context: DecisionContext) -> None:
        if (context.game_type or state.game_name) == "pokemon_vgc_doubles_draft":
            self._log.finish(state, context)

    def _decide(
        self, state: GameState, context: DecisionContext, obs: dict, evaluation: dict, started: float
    ) -> LegalAction | dict:
        legal = state.legal_actions
        if not legal:
            return dict(actions.PASS)
        first = legal[0]

        template = actions.template_of(first)
        kind = template.get("type")
        agent_id = getattr(context, "agent_id", None)
        try:
            learn.from_observation(obs, template)
            self._cards.observe(obs, agent_id)
            cards = self._cards.cards()
        except Exception:
            logger.debug("Could not load this observation's card sets", exc_info=True)
            cards = []
        try:
            if first.action_id.startswith("draft_pick:"):
                self._preview_clock.last_draft_at = started
                pick = draft.choose_from_actions(
                    obs, agent_id=agent_id, legal_actions=legal, pool_cards=cards
                )
                if pick is not None:
                    evaluation["source"] = "draft_score"
                    return pick
                return first
            if kind == "select_lineup":
                now = monotonic()
                deadline, source = self._preview_clock.finish_by(obs, state.raw, started, now)
                evaluation["preview_clock"] = {"source": source, "budget_seconds": round(max(0, deadline - now), 3)}
                plan = self._lineup(template, obs, cards, evaluation, deadline, getattr(context, "seat_position", None))
                if plan is not None:
                    return plan
            if kind == "doubles_turn":
                return self._turn(template, obs, cards, evaluation, started=started)
        except Exception:
            evaluation["source"] = "legal_fallback"
            logger.exception("Could not evaluate the Pokémon decision")

        if kind == "select_lineup":
            roster = list(dict.fromkeys(actions.roster_of(template)))
            if len(roster) >= 4:
                return {"type": kind, "bring": roster[:4], "leads": roster[:2]}
        if kind == "doubles_turn":
            fallback = simsearch.without_spent_openers(actions.with_live_targets(template, obs), obs)
            return actions.fallback_turn(fallback) or first
        return first

    def _lineup(self, template: dict, obs: dict, cards: list[dict], evaluation: dict, deadline: float,
                seat_position: int | None = None) -> dict | None:
        evaluation["lineup_llm"] = {"status": "not_simulated"}
        if self._sim.usable and deadline - monotonic() >= simsearch.ENGINE_GRACE_SECONDS + MIN_PREVIEW_SIM_SECONDS:
            try:
                picked = lineup.engine_lineups(template, obs, pool_cards=cards)
                if picked:
                    ours, foes = picked
                    result = self._preview_search(ours, foes, obs, cards, deadline, evaluation, seat_position)
                    if result and result["rollouts"]:
                        risks = result[PREVIEW_RISK_METRIC]
                        best = lineup.best_simulated(result["values"], risks)
                        evaluation.update(
                            source="simulator", rollouts=result["rollouts"], search_ms=result.get("ms"),
                            mean_value=result["values"][best], worst_value=result["worst"][best],
                            risk_metric=PREVIEW_RISK_METRIC, risk_value=risks[best],
                        )
                        return ours[best][0]
            except Exception:
                logger.debug("Could not simulate Team Preview", exc_info=True)

        ranked = lineup.generate_candidate_lineups(template, obs, pool_cards=cards, max_candidates=1)
        plan = ranked[0][0] if ranked else lineup.choose_lineup(template, obs, pool_cards=cards)
        if plan is not None:
            evaluation["source"] = "lineup_heuristic"
        return plan

    def _preview_search(
        self, ours: list, foes: list, obs: dict, cards: list[dict], deadline: float, evaluation: dict,
        seat_position: int | None = None,
    ) -> dict | None:
        our_teams = [[{"species": sp} for sp in species] for _, species in ours]
        their_teams = [([{"species": sp} for sp in species], weight) for species, weight in foes]
        request = simsearch.lineup_request(our_teams, their_teams, cards)
        needs_draft_record = request is None
        if needs_draft_record and self._lead_predictor.enabled:
            request, obs = request_with_drafted_forms(our_teams, their_teams, obs, cards)
        if request is None:
            return None
        simsearch.apply_preview_genders(request, obs, seat_position)
        rule_openings = request["theirs"]
        sim_deadline = deadline - simsearch.ENGINE_GRACE_SECONDS
        # With a short clock, reserve at least half the remaining time for the simulation grid.
        reserve = min(PREVIEW_SIM_SECONDS, max(MIN_PREVIEW_SIM_SECONDS, (sim_deadline - monotonic()) / 2))
        try:
            openings, report = self._lead_predictor.expand(
                rule_openings, obs, cards, sim_deadline - reserve
            )
            request["theirs"] = openings
        except Exception:
            # A prediction failure still leaves the original weighted simulator request playable.
            groups = []
            for entry in rule_openings:
                four = [mon["set"]["species"] for mon in entry["mons"]]
                groups.append({"four": four, "group_weight": entry["w"], "rule_leads": four[:2],
                               "rule_weight": entry["w"]})
            report = {"status": "prediction_error", "alternatives": 0, "openings": len(rule_openings), "groups": groups}
        evaluation["lineup_llm"] = report
        if needs_draft_record:
            report["used_public_draft_forms"] = True
            if len(request["theirs"]) == len(rule_openings):
                return None
        seconds = min(PREVIEW_SIM_SECONDS, sim_deadline - monotonic())
        result = self._sim.lineups(request, int(seconds * 1000)) if seconds >= 0.001 else None
        expected = len(request["ours"]) * len(request["theirs"])
        report["expected_matchups"] = expected
        report["covered_matchups"] = result.get("coveredMatchups", 0) if result else 0
        if report["covered_matchups"] < expected:
            report["status"] = "incomplete_simulation"
            return None
        return result

    def _turn(self, template: dict, obs: dict, cards: list[dict], evaluation: dict, *, started: float | None = None) -> dict:
        deadline = (monotonic() if started is None else started) + budget.budget_of(obs).affordable
        self._turn_fallback.observe(obs)
        # A mid-turn update can carry just a suffix. Keep using this seat's earlier public events.
        history = self._turn_fallback.history.get("protocol_log")
        battle_obs = {**obs, "protocol_log": history} if history and history != obs.get("protocol_log") else obs
        live_template = actions.with_live_targets(template, obs)
        turn = observation.turn(obs)
        forced = any(observation.force_switch(obs))
        ours = observation.active_pokemon(obs)
        team = obs.get("team")
        species_by_key = {key: observation.normalize_species(mon.get("species"))
                          for key, mon in team.items() if isinstance(mon, dict)} if isinstance(team, dict) else {}
        self._memory.observe(ours, turn, forced=forced)
        self._memory.observe_foes(observation.opponent_active_pokemon(obs), turn, forced=forced)
        try:
            plan = self._search_turn(live_template, battle_obs, cards, turn, forced, evaluation, deadline)
        except Exception:
            logger.debug("Could not simulate the battle turn", exc_info=True)
            evaluation["simulator_status"] = "search_error"
            plan = None
        if plan is None:
            live_template = simsearch.without_spent_openers(live_template, battle_obs)
            try:
                committed = {species_by_key.get(key, key): order
                             for key, order in self._orders_by_turn.get(turn, {}).items()}
                plan, report = self._turn_fallback.choose(
                    template, obs, self._cards, self._memory, committed, deadline, playable_template=live_template
                )
                evaluation["turn_llm"] = report
                if plan is not None:
                    evaluation["source"] = "llm_fallback"
            except Exception:
                evaluation["turn_llm"] = {"status": "decision_error"}
        if plan is None:
            plan = battle.choose_turn(live_template, battle_obs, pool_cards=cards, memory=self._memory)
            if plan is not None:
                evaluation["source"] = "battle_heuristic"
        if plan is None:
            plan = actions.fallback_turn(live_template)
        if plan is None:
            raise ValueError("The doubles template has no legal pair of actions")
        if not forced and turn is not None:
            orders = self._orders_by_turn[turn] = {}
            team_keys = {species: key for key, species in species_by_key.items()}
            for slot, mon in enumerate(ours):
                choice = plan.get(f"slot_{slot}", {})
                if mon and choice.get("type") == "move":
                    species = observation.normalize_species(mon.get("species"))
                    orders[team_keys.get(species, species)] = choice
        self._memory.record(ours, plan)
        self._turn_fallback.our_choices.append({"turn": turn, "action": plan})
        return plan

    def _search_turn(
        self, template: dict, obs: dict, cards: list[dict], turn: int | None, forced: bool, evaluation: dict,
        deadline: float,
    ) -> dict | None:
        if forced:
            only = actions.only_switch_turn(template)
            if only is not None:
                evaluation["source"] = "only_legal_switch"
                return only
        if not self._sim.usable:
            evaluation["simulator_status"] = "unavailable"
            return None
        available = deadline - monotonic() - simsearch.ENGINE_GRACE_SECONDS
        if available < 1.5:
            evaluation["simulator_status"] = "insufficient_time"
            return None
        seconds = 3.0 if forced else (8.0 if (turn or 1) <= 1 else 6.0)
        preview = self._turn_fallback.preview.get("observation")
        board = simsearch.build_state(obs, cards, orders_by_turn=self._orders_by_turn, preview=preview,
                                      opening_groups=self._turn_fallback.preview.get("opponent_opening_hypotheses"))
        if board is None:
            evaluation["simulator_status"] = "state_unavailable"
            return None
        board["rootOptions"] = {
            slot.get("slot", i): actions.options_of(slot) for i, slot in enumerate(actions.slots_of(template))
        }
        if "pendingMoves" in board:
            board["switchOptions"] = {
                slot.get("slot", i): [observation.normalize_species(o.get("species")) for o in actions.switches_of(slot)]
                for i, slot in enumerate(actions.slots_of(template))
            }
        seconds = min(deadline - monotonic() - simsearch.ENGINE_GRACE_SECONDS, seconds)
        if seconds < 0.001:
            evaluation["simulator_status"] = "insufficient_time"
            return None
        review = BattleReview(obs, board, deadline - seconds - simsearch.ENGINE_GRACE_SECONDS,
                              template=template, remembered=self._review_evidence, preview=preview,
                              orders_by_turn=self._orders_by_turn)
        evaluation["rebuild_audit"] = review.report
        result = self._sim.search(board, int(seconds * 1000), review=review.inspect, deadline=deadline)
        if result is None and review.report["status"] in ("awaiting_snapshot", "rebuilding"):
            review.report["status"] = "snapshot_unavailable"
        if result and result.get("rollouts") != 0:
            for candidate in result["ranked"]:
                plan = simsearch.to_action(candidate, template)
                if plan is not None:
                    evaluation.update(
                        source="simulator", rollouts=result.get("rollouts"), search_ms=result.get("ms"),
                        value=candidate.get("value"), worst_value=candidate.get("worst"),
                    )
                    if candidate.get("samplesByBench"):
                        evaluation["opponent_benches"] = [
                            {"team": s["team"], "weight": s["weight"], "rollouts": s["rollouts"],
                             "chosen_action_samples": n}
                            for s, n in zip(result["opponentScenarios"], candidate["samplesByBench"], strict=True)
                        ]
                    if forced:
                        evaluation["switch_candidates"] = [
                            {"slots": row["slots"], "samples": row.get("samples"), "value": row.get("value")}
                            for row in result["ranked"]
                        ]
                    return plan
        evaluation["simulator_status"] = "no_legal_plan" if result else "no_result"
        return None
