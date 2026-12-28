"""Moves a small, stable share of the work to a new bundle, and moves it back if that goes wrong."""

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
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
    """What the candidate has done so far in this rollout."""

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
            past = [r for r in self._session.all(Release) if r.model == self.candidate]
            if any(r.decision is ReleaseDecision.ROLLBACK for r in past):
                raise PolicyViolation("quarantined", "this bundle was withdrawn before")
            reason = self._objection()
            if reason is not None:
                raise PolicyViolation("objection", reason)
            self._approved_by = approved_by
            self._record(ReleaseDecision.STAGE, f"{self._share:.0%} of the work")
            self._started = self._clock()

    def _require_accepted(self) -> None:
        """The evidence must be about this very model, under these very pass marks."""
        if self._bundle.evaluation_id is None:
            raise PolicyViolation("missing_evidence", "the bundle names no evaluation")
        evaluation = self._session.get(self._bundle.evaluation_id)
        tested = self._bundle.adapter or self._bundle.model
        if (
            not isinstance(evaluation, Evaluation)
            or evaluation.split is not Split.RELEASE
            or evaluation.model != tested.digest()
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

    def report_outcome(self, unit: str, bundle: str, errors: tuple[str, ...]) -> None:
        """May arrive long after the reply, and after a promotion."""
        if bundle != self.candidate:
            return
        with self._lock:
            self._seen.outcomes[unit] = errors
            serious = sorted(set(errors) & set(self._policy.critical_errors))
            if serious:
                self._roll_back(f"{', '.join(serious)} on {unit}")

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
            if enough and replies >= self._policy.latency_replies and self._wider:
                self._share, self._before = self._wider.pop(0), known
                self._started = self._clock()
                self._record(ReleaseDecision.STAGE, f"{self._share:.0%} of the work")
            elif enough and replies >= self._policy.latency_replies:
                self._record(ReleaseDecision.PROMOTE, f"{known} outcomes without a critical error")
            elif (expected := self._outcomes_in_time(known)) is not None:
                self._roll_back(f"only {expected} outcomes in the time allowed")
            return self.decision

    def _outcomes_in_time(self, known: int) -> int | None:
        """How many there will be, if that is too few. None while there is hope."""
        assert self._started is not None
        policy, since = self._policy, known - self._before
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
            self._roll_back(f"{slow} of {len(recent)} replies took more than {limit:.0f} ms")

    def _roll_back(self, reason: str) -> None:
        if self.decision not in (ReleaseDecision.STAGE, ReleaseDecision.PROMOTE):
            return
        noticed = self._clock()
        # Traffic first, paperwork second: from here on every request goes to the incumbent.
        self.decision = ReleaseDecision.ROLLBACK
        healthy = _is_healthy(self._engines[self.incumbent])
        seconds = self._clock() - noticed
        self.receipt = RollbackReceipt(
            release_id=self._record(ReleaseDecision.ROLLBACK, reason),
            withdrawn=self.candidate,
            restored=self.incumbent,
            reason=reason,
            recovery_seconds=seconds,
            incumbent_healthy=healthy,
            within_limit=healthy and seconds <= self._policy.maximum_recovery_seconds,
            unfinished_units=tuple(sorted(self._seen.units - self._seen.outcomes.keys())),
        )

    def _record(self, decision: ReleaseDecision, reason: str) -> str:
        record = _release(
            self._acceptance,
            decision,
            self.candidate,
            self.incumbent,
            reason,
            self._bundle.evaluation_id,
            self._approved_by,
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
    for release in session.all(Release):
        match release.decision:
            case ReleaseDecision.STAGE | ReleaseDecision.ROLLBACK:
                serving = release.previous_model
            case ReleaseDecision.PROMOTE:
                serving = release.model
    return serving


def recover(session: Session, acceptance: AcceptancePolicy, original: str) -> str:
    """The bundle to serve after a restart, from the ledger alone.

    A rollout that was cut short is withdrawn: what it had seen so far went with the process.
    """
    releases = session.all(Release)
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
    )


def _is_healthy(engine: Engine) -> bool:
    """One short reply shows that the incumbent still answers."""
    try:
        engine.generate([{"role": "user", "content": "ping"}], [], Decoding(max_tokens=1))
    except Exception:
        # Whatever is wrong here, the rollback itself must be completed and recorded.
        return False
    return True
