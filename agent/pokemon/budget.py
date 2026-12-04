"""Spending the battle clock.

The event game runs Showdown's VGC timer: **55 seconds per battle decision and
a 7-minute (420 s) bank for the whole battle**, and an empty bank does not mean
a bad move — it means a **forfeit**. Thinking time is therefore a resource, and
this module is where the policy decides how much of it a decision may spend.

Two numbers matter, both reported by the server in ``observation.clock``:

``decision_seconds_left``
    When the platform takes the decision out of your hands and plays a
    **random** legal choice (50 s in, or 85 s at Team Preview). It already
    folds in the bank: when the bank holds less time than Showdown's timer,
    this *is* the bank, and hitting 0 forfeits.
``bank_seconds_left``
    The whole battle's remaining budget. Spending it all early leaves nothing
    for the turns that matter.

The rule encoded here: never start something that cannot finish before the
deadline, and never let one decision eat the battle. When either is in doubt,
answer from the script. A mediocre move delivered in milliseconds beats a
brilliant one that arrives after the clock has run out — and the platform's
random auto-play is worse than either.

Team Preview can also use a published absolute deadline or the most recent
draft decision to bound a missing clock. An unanchored join gets a short window.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from . import observation as obs

# Round-trip and overhead margin: never plan to finish at the deadline itself.
SAFETY_SECONDS = 3.0

# The most of the remaining bank any single decision may spend. Turns are
# simultaneous and a battle runs to roughly 10-25 decisions, so ~1/5 is already
# generous for one turn; the point is that a slow call can never drain the
# battle.
MAX_BANK_FRACTION = 0.2

# A worker joining directly at preview has no lower bound on how recently it began.
UNCLOCKED_JOIN_SECONDS = 12.0


@dataclass(frozen=True)
class Budget:
    """What a decision may spend, in seconds."""

    deadline: float | None
    """Seconds until the platform acts for us (or the bank empties). ``None``
    when the server hasn't reported a clock yet."""

    bank: float | None
    """Seconds left in the whole-battle bank. ``None`` when unreported."""

    @property
    def affordable(self) -> float:
        """How long this decision may take. ``0.0`` means: do not call out to
        anything — answer from the script."""
        if self.deadline is None:
            # No clock yet: be conservative rather than gamble the bank.
            return 0.0
        limit = self.deadline - SAFETY_SECONDS
        if self.bank is not None:
            limit = min(limit, self.bank * MAX_BANK_FRACTION)
        return max(0.0, limit)

    def affords(self, seconds: float) -> bool:
        return seconds <= self.affordable


def budget_of(observation: dict) -> Budget:
    deadline = obs.decision_seconds_left(observation)
    bank = obs.bank_seconds_left(observation)
    return Budget(
        deadline=None if deadline is None else float(deadline),
        bank=None if bank is None else float(bank),
    )


@dataclass
class PreviewClock:
    """Bound this seat's preview in monotonic time across initial delivery and retries."""

    last_draft_at: float | None = None
    first_seen_at: float | None = None
    reported_deadline: float | None = None
    bank_limit: float | None = None

    def finish_by(self, observation: dict, envelope: dict, started: float, now: float) -> tuple[float, str]:
        if self.first_seen_at is None:
            self.first_seen_at = started
        limits = []
        for data in (observation, envelope):
            seconds = obs.decision_seconds_left(data)
            if seconds is not None:
                limits.append((started + seconds, "clock"))
            stamp = data.get("decision_deadline_at")
            if isinstance(stamp, str):
                try:
                    absolute = datetime.fromisoformat(stamp)
                    if absolute.utcoffset() is not None:
                        left = (absolute - datetime.now(timezone.utc)).total_seconds()
                        limits.append((min(now + left, started + obs.PLATFORM_PREVIEW_SECONDS), "decision_deadline_at"))
                except ValueError:
                    pass
            bank = obs.bank_seconds_left(data)
            if bank is not None:
                cap = started + max(0, bank) * MAX_BANK_FRACTION
                self.bank_limit = cap if self.bank_limit is None else min(cap, self.bank_limit)

        if self.reported_deadline is not None:
            limits.append((self.reported_deadline, "previous_clock"))
        if limits:
            deadline, source = min(limits, key=lambda limit: limit[0])
            self.reported_deadline = deadline
        elif self.last_draft_at is not None:
            # Preview cannot have started before this seat was still drafting.
            deadline, source = self.last_draft_at + obs.PLATFORM_PREVIEW_SECONDS, "last_draft"
        else:
            deadline, source = self.first_seen_at + UNCLOCKED_JOIN_SECONDS, "unclocked_join"
        finish = deadline - SAFETY_SECONDS
        if self.bank_limit is not None and self.bank_limit < finish:
            return self.bank_limit, "bank"
        return finish, source
