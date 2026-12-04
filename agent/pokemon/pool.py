"""Keep this match's open team sheets and remember new draft sets for later matches."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from . import observation

POOL_PATH = Path(__file__).with_name("pool.json")
CACHE_PATH = Path(__file__).resolve().parents[2] / ".pokemon-cache.sqlite3"
logger = logging.getLogger(__name__)


class MatchCards:
    """Live sets take precedence over the local catalog, including for roster stubs."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self._path = CACHE_PATH if cache_path is None else cache_path
        seed = json.loads(POOL_PATH.read_text(encoding="utf-8"))["cards"]
        self._catalog = {card["card_id"]: card for card in seed}
        self._seen: dict[str, dict] = {}
        self._picks: list[dict] = []
        if self._path.is_file():
            try:
                with closing(sqlite3.connect(self._path, timeout=0.2)) as db:
                    for card_id, data in db.execute("SELECT card_id, data FROM cards"):
                        cached = json.loads(data)
                        if not isinstance(cached, dict):
                            continue
                        cached.pop("gender", None)  # An earlier match can draw a different gender for this card.
                        self._catalog[card_id] = cached
            except (sqlite3.Error, ValueError):
                logger.debug("Could not load the saved draft sets", exc_info=True)

    def _remember(self, card: dict, owner: str | None = None) -> dict | None:
        card_id = card.get("card_id")
        if not isinstance(card_id, str) or not card_id or not card.get("species"):
            return None
        previous = self._seen.get(card_id, self._catalog.get(card_id, {}))
        fields = {k: v for k, v in card.items() if v not in (None, "", [], {}) and not k.startswith("_")}
        merged = {**previous, **fields}
        if owner:
            merged["_owner"] = owner
        self._seen[card_id] = merged
        return merged

    def observe(self, obs: dict, agent_id: str | None) -> None:
        updates = {}
        picks = observation.picks(obs)
        if picks and len(picks) >= len(self._picks):
            self._picks = []
            for pick in picks:
                public = {k: v for k, v in pick.items() if k != "seat_id"}
                if agent_id and pick.get("seat_id"):
                    public["side"] = "ours" if pick["seat_id"] == agent_id else "theirs"
                self._picks.append(public)
        for card in observation.pool_of(obs):
            merged = self._remember(card)
            if merged and card.get("moves"):
                card_id = merged["card_id"]
                public_set = {k: v for k, v in merged.items() if k not in ("_owner", "gender")}
                if self._catalog.get(card_id) != public_set:
                    updates[card_id] = public_set
        for seat, roster in observation.rosters(obs).items():
            owner = ("ours" if seat == agent_id else "theirs") if agent_id else None
            for card in roster:
                self._remember(card, owner)
        if updates:
            # Separate seat processes can discover different cards in the same draft.
            try:
                with closing(sqlite3.connect(self._path, timeout=0.2)) as db, db:
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS cards (card_id TEXT PRIMARY KEY, data TEXT NOT NULL)"
                    )
                    db.executemany(
                        "INSERT OR REPLACE INTO cards (card_id, data) VALUES (?, ?)",
                        ((key, json.dumps(card)) for key, card in updates.items()),
                    )
            except sqlite3.Error:
                logger.debug("Could not save the draft sets", exc_info=True)
            else:
                self._catalog.update(updates)

    def cards(self) -> list[dict]:
        return [*self._seen.values(), *(card for key, card in self._catalog.items() if key not in self._seen)]

    def public_draft(self, obs: dict, preview: dict, protocol: list) -> dict:
        """Distinguish observed draft cards from catalog references after a partial draft or reconnect."""
        rosters = observation.your_roster(preview) + observation.opponent_roster(preview)
        for field in ("team", "opponent_team"):
            team = obs.get(field)
            if isinstance(team, dict):
                rosters.extend(mon for mon in team.values() if isinstance(mon, dict))
        missing = {observation.normalize_species(mon.get("species")) for mon in rosters}
        for line in protocol:
            if isinstance(line, str) and line.startswith("|poke|"):
                parts = line.split("|")
                if len(parts) >= 4:
                    missing.add(observation.normalize_species(parts[3].split(",")[0]))
        missing.discard("")
        missing.difference_update(observation.normalize_species(c.get("species")) for c in self._seen.values() if c.get("moves"))
        reference = [c for c in self._catalog.values() if observation.normalize_species(c.get("species")) in missing]
        return {"cards": list(self._seen.values()), "picks": self._picks, "unconfirmed_catalog_sets": reference}
