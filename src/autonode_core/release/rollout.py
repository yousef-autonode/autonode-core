"""Moves a small, stable share of the work to a new bundle, and moves it back if that goes wrong."""

import hashlib
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import NormalDist
from typing import Annotated, Any, Self

from pydantic import Field, model_validator

from autonode_core.contracts import Evaluation, Provenance, Release, ReleaseDecision, ReleaseMode
from autonode_core.contracts.base import Contract, Digest, Identifier, Name
from autonode_core.contracts.records import Split
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.models.engine import Decoding, Engine, EngineError, Generation, Message
from autonode_core.policy.acceptance import AcceptancePolicy, Automation
from autonode_core.release.bundle import Bundle
from autonode_core.store import Session


class RolloutPolicy(Contract):
    """Fixed before the rollout starts."""

    # The share of units, such as customers' cases, that the candidate handles.
    share: float = Field(gt=0, le=0.5)
    # Larger shares to go through before the promotion. Each needs its own outcomes and time.
    then: tuple[Annotated[float, Field(gt=0, lt=1)], ...] = ()
    # Units with a known outcome before the candidate may be promoted.
    minimum_outcomes: int = Field(ge=1)
    # Without enough outcomes by then, the incumbent stays.
    maximum_wait_seconds: float = Field(gt=0)
    # Only for work that arrives steadily: from here on, go back at once if the outcomes come too
    # slowly to reach the minimum in time.
    pace_after_seconds: float | None = Field(default=None, gt=0)
    # Any single one of these ends the rollout.
    critical_errors: tuple[Name, ...] = Field(min_length=1)
    # Of the candidate's latest replies, this many, at most 5% may exceed the limit.
    latency_replies: int = Field(default=100, ge=40)
    maximum_latency_ms: float = Field(gt=0)
    maximum_recovery_seconds: float = Field(gt=0)
    # Of the work that both handle at the same time, the share that the candidate must be proven to
    # solve more often than the incumbent. 0 means any proven gain. None is only for a change that
    # is not meant to solve more: then errors and speed are all that is checked.
    minimum_live_gain: float | None = Field(ge=-1, lt=1)
    # How often the gain is looked at: after minimum_outcomes, after twice as many, and so on. Each
    # look asks for more certainty, so that several are not several chances to be lucky.
    looks: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _shares_rise(self) -> Self:
        shares = (self.share, *self.then)
        if any(after <= before for before, after in pairwise(shares)):
            raise ValueError("each share must be larger than the one before")
        return self


class Served(Contract):
    """Which bundle answered one request."""

    unit: Identifier
    bundle: Digest
    latency_ms: float
    # Set when the candidate failed and the incumbent answered instead.
    failed_over_from: Digest | None = None


class RollbackReceipt(Contract):
    release_id: Identifier
    withdrawn: Digest
    restored: Digest
    reason: str
    recovery_seconds: float
    incumbent_healthy: bool
    within_limit: bool
    # Work the withdrawn bundle had started. Going back to the old model does not undo it.
    unfinished_units: tuple[Identifier, ...]


@dataclass
class _Seen:
    """What the candidate has done so far in this rollout, and what the incumbent solved."""

    # Whether each unit was solved, by who handled it.
    solved: dict[str, bool] = field(default_factory=dict)
    solved_by_incumbent: dict[str, bool] = field(default_factory=dict)
    outcomes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    units: set[str] = field(default_factory=set)
    latencies_ms: list[float] = field(default_factory=list)


class Rollout:
    """One candidate beside one incumbent. The incumbent stays loaded throughout."""

    def __init__(
        self,
        session: Session,
        incumbent: tuple[Bundle, Engine],
        candidate: tuple[Bundle, Engine],
        acceptance: AcceptancePolicy,
        policy: RolloutPolicy,
        log: Callable[[Served], None],
        clock: Callable[[], float] = time.monotonic,
        objection: Callable[[], str | None] = lambda: None,
    ) -> None:
        for bundle, _ in (incumbent, candidate):
            if bundle.scope_id != acceptance.scope_id:
                raise PolicyViolation("wrong_scope", f"the bundle belongs to {bundle.scope_id}")
        self.incumbent, self.candidate = incumbent[0].digest(), candidate[0].digest()
        if self.incumbent == self.candidate:
            raise ContractError("same_bundle", "there is nothing to roll out")
        self._engines = {self.incumbent: incumbent[1], self.candidate: candidate[1]}
        self._bundle = candidate[0]
        self._session, self._acceptance, self._policy = session, acceptance, policy
        self._log, self._clock = log, clock
        # Asked before starting and before promoting. A reason, such as an emergency stop, ends it.
        self._objection = objection
        self._seen = _Seen()
        self._lock = threading.RLock()
        self._started: float | None = None
        self._share, self._wider = policy.share, list(policy.then)
        # Outcomes that were known when the current share began.
        self._before = 0
        self._looked, self._proven = 0, policy.minimum_live_gain is None
        self._approved_by: str | None = None
        self.decision: ReleaseDecision | None = None
        self.receipt: RollbackReceipt | None = None

    def start(self, approved_by: str | None) -> None:
        """Without a person's approval, the acceptance policy must allow automatic promotion."""
        # Agreeing in advance to go back is a condition for going forward.
        self._acceptance.require_automatic(Automation.ROLLBACK, frozenset())
        if approved_by is None:
            self._acceptance.require_automatic(Automation.PROMOTE, frozenset({Split.RELEASE}))
        with self._lock:
            if self.decision is not None:
                raise ContractError("already_started", self.decision)
            self._require_accepted()
            releases = self._session.all(Release)
            past = [r for r in releases if r.model == self.candidate]
            # By model too: every test gives the same model another bundle name.
            if any(r.decision is ReleaseDecision.ROLLBACK for r in past) or (
                self._tested() in quarantined(self._session)
            ):
                raise PolicyViolation("quarantined", "this model was withdrawn before")
            reason = self._objection()
            if reason is not None:
                raise PolicyViolation("objection", reason)
            self._approved_by = approved_by
            self._record(ReleaseDecision.STAGE, f"{self._share:.0%} of the work")
            self._started = self._clock()

    def _tested(self) -> str:
        return (self._bundle.adapter or self._bundle.model).digest()

    def _require_accepted(self) -> None:
        """The evidence must be about this very model with everything around it, under these very
        pass marks."""
        if self._bundle.evaluation_id is None:
            raise PolicyViolation("missing_evidence", "the bundle names no evaluation")
        evaluation = self._session.get(self._bundle.evaluation_id)
        if (
            not isinstance(evaluation, Evaluation)
            or evaluation.split is not Split.RELEASE
            or evaluation.model != self._tested()
            or evaluation.configuration != self._bundle.configuration()
            or evaluation.acceptance_policy_digest != self._acceptance.digest()
        ):
            raise PolicyViolation("wrong_evidence", "the evaluation is not about this release")
        if evaluation.metrics.get("accepted") != 1:
            raise PolicyViolation("not_accepted", "the candidate did not meet the pass marks")

    def bundle_for(self, unit: str) -> str:
        """The same unit gets the same bundle until the share grows or the rollout ends. Changing
        halfway is safe, because every request carries the whole conversation."""
        # No lock: work for the incumbent must never wait for a rollback to finish.
        decision = self.decision
        if decision is ReleaseDecision.PROMOTE:
            return self.candidate
        if decision is not ReleaseDecision.STAGE:
            return self.incumbent
        drawn = hashlib.sha256(f"{self.candidate}/{unit}".encode()).digest()
        share = int.from_bytes(drawn[:8], "big") / 2**64
        return self.candidate if share < self._share else self.incumbent

    def engine_for(self, unit: str) -> Engine:
        return _Routed(self, unit)

    def report_outcome(
        self, unit: str, bundle: str, errors: tuple[str, ...], success: bool | None = None
    ) -> None:
        """May arrive long after the reply, and after a promotion. Report the incumbent's too: the
        candidate is compared with them. success is needed for that comparison."""
        if bundle != self.candidate:
            if success is not None and bundle == self.incumbent:
                with self._lock:
                    self._seen.solved_by_incumbent[unit] = success
            return
        with self._lock:
            self._seen.outcomes[unit] = errors
            if success is not None:
                self._seen.solved[unit] = success
            serious = sorted(set(errors) & set(self._policy.critical_errors))
            if serious:
                self._roll_back(f"{', '.join(serious)} on {unit}", quarantine=True)
            # Far surer than the promotion has to be, because this is looked at all the time.
            elif self._policy.minimum_live_gain is not None and self._live_gain(0.999)[1] < 0:
                self._roll_back(self._compared(), quarantine=True)

    def standing(self) -> dict[str, float | str | None]:
        """How far it is, for people who watch."""
        with self._lock:
            seen = self._seen
            return {
                "share": self._share,
                "decision": self.decision,
                "handled": len(seen.units),
                "known": len(seen.outcomes),
                # Every time its share of the work grows, this many more have to be known.
                "needed": self._policy.minimum_outcomes,
                "counted": len(seen.outcomes) - self._before,
                "solved": sum(seen.solved.values()),
                "known_of_old": len(seen.solved_by_incumbent),
                "solved_by_old": sum(seen.solved_by_incumbent.values()),
            }

    def check(self) -> ReleaseDecision | None:
        """Promote, go back or keep waiting. Call it regularly."""
        with self._lock:
            if self.decision is not ReleaseDecision.STAGE or self._started is None:
                return self.decision
            reason = self._objection()
            if reason is not None:
                self._roll_back(reason)
                return self.decision
            known, replies = len(self._seen.outcomes), len(self._seen.latencies_ms)
            enough = known - self._before >= self._policy.minimum_outcomes
            if enough and not self._proven:
                self._look()
                # Not proven is not harmful, so the model may try again in a later release.
                if not self._proven and self._looked >= self._policy.looks:
                    self._roll_back(f"no proven gain on live work: {self._compared()}")
                    return self.decision
                enough = self._proven
            if enough and replies >= self._policy.latency_replies and self._wider:
                self._share, self._before = self._wider.pop(0), known
                self._started = self._clock()
                self._record(ReleaseDecision.STAGE, f"{self._share:.0%} of the work")
            elif enough and replies >= self._policy.latency_replies:
                why = f"{known} outcomes without a critical error"
                if self._policy.minimum_live_gain is not None:
                    why += f", {self._compared()}"
                self._record(ReleaseDecision.PROMOTE, why)
            elif (expected := self._outcomes_in_time(known)) is not None:
                why = f"only {expected} outcomes in the time allowed"
                if self._looked and not self._proven:
                    why = f"no proven gain in the time allowed: {self._compared()}"
                self._roll_back(why)
            return self.decision

    def cancel(self, reason: str) -> None:
        """End it before it is decided, for something the candidate is not to blame for."""
        with self._lock:
            if self.decision is ReleaseDecision.STAGE:
                self._roll_back(reason)

    def _look(self) -> None:
        """Is the gain proven by now?"""
        policy = self._policy
        due = min(self._controls() // policy.minimum_outcomes, policy.looks)
        if policy.minimum_live_gain is not None and due > self._looked:
            self._looked = due
            level = 1 - (1 - self._acceptance.confidence) / policy.looks
            self._proven = self._live_gain(level)[0] > policy.minimum_live_gain

    def _controls(self) -> int:
        """How many comparable results there are, on the side that has fewer."""
        return min(len(self._seen.solved), len(self._seen.solved_by_incumbent))

    def _live_gain(self, confidence: float | None = None) -> tuple[float, float]:
        """Between which values the difference in solved work lies (Agresti and Caffo)."""
        new, old = self._seen.solved.values(), self._seen.solved_by_incumbent.values()
        # Too few to say anything, whatever the formula gives.
        if self._controls() < 20:
            return -1, 1
        shares = [(sum(side) + 1) / (len(side) + 2) for side in (new, old)]
        spread = math.sqrt(
            sum(p * (1 - p) / (len(side) + 2) for p, side in zip(shares, (new, old), strict=True))
        )
        level = confidence or self._acceptance.confidence
        reach = NormalDist().inv_cdf((1 + level) / 2) * spread
        return shares[0] - shares[1] - reach, shares[0] - shares[1] + reach

    def _compared(self) -> str:
        new, old = self._seen.solved.values(), self._seen.solved_by_incumbent.values()
        return f"solved {sum(new)} of {len(new)}, the model in use {sum(old)} of {len(old)}"

    def _outcomes_in_time(self, known: int) -> int | None:
        """How many there will be, if that is too few. None while there is hope."""
        assert self._started is not None
        policy, since = self._policy, known - self._before
        if policy.minimum_live_gain is not None:
            since = min(since, self._controls())
        passed = self._clock() - self._started
        if passed > policy.maximum_wait_seconds:
            return since
        if policy.pace_after_seconds is None or passed < policy.pace_after_seconds:
            return None
        expected = int(since / passed * policy.maximum_wait_seconds)
        return expected if expected < policy.minimum_outcomes else None

    def generate(
        self, unit: str, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        chosen = self.bundle_for(unit)
        if chosen == self.incumbent:
            reply = self._engines[chosen].generate(messages, tools, decoding)
            self._log(Served(unit=unit, bundle=chosen, latency_ms=reply.latency_ms))
            return reply
        with self._lock:
            self._seen.units.add(unit)
        try:
            reply = self._engines[chosen].generate(messages, tools, decoding)
        except EngineError as error:
            with self._lock:
                self._roll_back(f"the engine failed: {error.code}")
            # Asking again is safe, because a reply alone changes nothing outside.
            reply = self._engines[self.incumbent].generate(messages, tools, decoding)
            self._log(
                Served(
                    unit=unit,
                    bundle=self.incumbent,
                    latency_ms=reply.latency_ms,
                    failed_over_from=chosen,
                )
            )
            return reply
        self._log(Served(unit=unit, bundle=chosen, latency_ms=reply.latency_ms))
        with self._lock:
            self._seen.latencies_ms.append(reply.latency_ms)
            self._check_latency()
        return reply

    def _check_latency(self) -> None:
        limit = self._policy.maximum_latency_ms
        recent = self._seen.latencies_ms[-self._policy.latency_replies :]
        slow = sum(latency > limit for latency in recent)
        # Counted against the full number, so a very slow model goes back after a few replies while
        # a single slow one changes nothing.
        if slow > 0.05 * self._policy.latency_replies:
            why = f"{slow} of {len(recent)} replies took more than {limit:.0f} ms"
            self._roll_back(why, quarantine=True)

    def _roll_back(self, reason: str, quarantine: bool = False) -> None:
        """quarantine is for faults of the model itself, not of the machine or the calendar."""
        if self.decision not in (ReleaseDecision.STAGE, ReleaseDecision.PROMOTE):
            return
        noticed = self._clock()
        # Traffic first, paperwork second: from here on every request goes to the incumbent.
        self.decision = ReleaseDecision.ROLLBACK
        healthy = _is_healthy(self._engines[self.incumbent])
        seconds = self._clock() - noticed
        self.receipt = RollbackReceipt(
            release_id=self._record(ReleaseDecision.ROLLBACK, reason, quarantine),
            withdrawn=self.candidate,
            restored=self.incumbent,
            reason=reason,
            recovery_seconds=seconds,
            incumbent_healthy=healthy,
            within_limit=healthy and seconds <= self._policy.maximum_recovery_seconds,
            unfinished_units=tuple(sorted(self._seen.units - self._seen.outcomes.keys())),
        )

    def _record(self, decision: ReleaseDecision, reason: str, quarantine: bool = False) -> str:
        record = _release(
            self._acceptance,
            decision,
            self.candidate,
            self.incumbent,
            reason,
            self._bundle.evaluation_id,
            self._approved_by,
            quarantine,
        )
        self._session.append(record)
        self.decision = decision
        return record.record_id


class _Routed:
    """Looks like one engine, so an agent does not know a rollout is going on."""

    def __init__(self, rollout: Rollout, unit: str) -> None:
        self._rollout, self._unit = rollout, unit

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        return self._rollout.generate(self._unit, messages, tools, decoding)


def in_use(session: Session, original: str) -> str:
    """The bundle that handles the work, or most of it during a rollout.

    original is the bundle in use before any release was recorded.
    """
    serving = original
    for release in _since(session, original):
        match release.decision:
            case ReleaseDecision.STAGE | ReleaseDecision.ROLLBACK:
                serving = release.previous_model
            case ReleaseDecision.PROMOTE:
                serving = release.model
    return serving


def _since(session: Session, original: str) -> list[Release]:
    """The releases that began with this bundle. Other workflows may share the ledger."""
    line, found = {original}, []
    for release in session.all(Release):
        if release.previous_model in line or release.model in line:
            line |= {release.model, release.previous_model}
            found.append(release)
    return found


def quarantined(session: Session) -> frozenset[str]:
    """The models that failed in use, whatever bundle they were in."""
    failed = {r.evaluation_id for r in session.all(Release) if r.quarantine}
    return frozenset(e.model for e in session.all(Evaluation) if e.record_id in failed)


def withdraw(session: Session, acceptance: AcceptancePolicy, original: str, reason: str) -> str:
    """Take the bundle in use out of use after it was promoted, and go back to the one before it.

    Returns the bundle that takes over. The model is quarantined.
    """
    acceptance.require_automatic(Automation.ROLLBACK, frozenset())
    active = in_use(session, original)
    promotions = [
        r
        for r in _since(session, original)
        if r.decision is ReleaseDecision.PROMOTE and r.model == active
    ]
    if not promotions:
        raise PolicyViolation("nothing_before", "there is no earlier bundle to go back to")
    last = promotions[-1]
    session.append(
        _release(
            acceptance,
            ReleaseDecision.ROLLBACK,
            active,
            last.previous_model,
            reason,
            last.evaluation_id,
            None,
            quarantine=True,
        )
    )
    return last.previous_model


def recover(session: Session, acceptance: AcceptancePolicy, original: str) -> str:
    """The bundle to serve after a restart, from the ledger alone.

    A rollout that was cut short is withdrawn: what it had seen so far went with the process.
    """
    releases = _since(session, original)
    if releases and releases[-1].decision is ReleaseDecision.STAGE:
        staged = releases[-1]
        reason = "the rollout was interrupted"
        session.append(
            _release(
                acceptance,
                ReleaseDecision.ROLLBACK,
                staged.model,
                staged.previous_model,
                reason,
                staged.evaluation_id,
                staged.approved_by,
            )
        )
    return in_use(session, original)


def _release(
    acceptance: AcceptancePolicy,
    decision: ReleaseDecision,
    model: str,
    previous: str,
    reason: str,
    evaluation_id: str | None,
    approved_by: str | None,
    quarantine: bool = False,
) -> Release:
    going_back = decision is ReleaseDecision.ROLLBACK
    automatic = going_back or approved_by is None
    return Release(
        scope_id=acceptance.scope_id,
        provenance=Provenance(source="autonode", producer="rollout"),
        decision=decision,
        mode=ReleaseMode.AUTOMATIC if automatic else ReleaseMode.MANUAL,
        model=model,
        previous_model=previous,
        evaluation_id=evaluation_id,
        acceptance_policy_digest=acceptance.digest(),
        approved_by=None if going_back else approved_by,
        reason=reason,
        quarantine=quarantine,
    )


def _is_healthy(engine: Engine) -> bool:
    """One short reply shows that the incumbent still answers."""
    try:
        engine.generate([{"role": "user", "content": "ping"}], [], Decoding(max_tokens=1))
    except Exception:
        # Whatever is wrong here, the rollback itself must be completed and recorded.
        return False
    return True
