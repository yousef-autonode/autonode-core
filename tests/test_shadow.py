"""A candidate that answers copies of live requests, and a rollout that widens in steps."""

import threading
from dataclasses import replace
from typing import Any

import pytest
from test_release import APPROVED, ROLLOUT, Engine, bundle

from autonode_core.contracts import Release, ReleaseDecision
from autonode_core.environments import run_attempt
from autonode_core.errors import ContractError
from autonode_core.models import Decoding, Generation, ModelAgent
from autonode_core.release import Rollout, Shadow, ShadowPolicy
from autonode_core.store import Session
from autonode_testbench.helpdesk import (
    HelpdeskSimulator,
    generate_cases,
    hasty_agent,
    task_spec,
)

SPEC = task_spec()
POLICY = ShadowPolicy(
    minimum_compared=50,
    maximum_dropped=0.05,
    maximum_failed=0.01,
    maximum_invalid=0.01,
    maximum_latency_ms=2000,
)


def handle(engine: Any, count: int = 40) -> list[Any]:
    receipts = []
    for case in generate_cases(1, count):
        agent = ModelAgent(engine, Decoding())
        receipts.append(run_attempt(SPEC, HelpdeskSimulator(), case, agent).receipt)
    return receipts


def test_live_work_is_the_same_with_and_without_a_shadow() -> None:
    alone, candidate = handle(Engine()), Engine(hasty_agent)
    shadow = Shadow(Engine(), candidate, SPEC, waiting=1000)
    assert handle(shadow) == alone
    report = shadow.finish()
    assert report.asked == report.compared + report.dropped and not report.dropped
    # The hasty agent orders again after a timeout, where the careful one looks first.
    assert report.same_action == report.compared - len(report.differences)
    assert 0 < len(report.differences) < report.compared / 4
    different = report.differences[0]
    assert different.incumbent.calls[0][0] == "look_up_record"
    assert different.candidate.calls[0][0] == "order_item"
    assert not report.obstacles(POLICY)


def test_a_slow_candidate_never_holds_up_live_work() -> None:
    go = threading.Event()

    class Stuck(Engine):
        def generate(self, *about: Any) -> Generation:
            assert go.wait(10)
            return super().generate(*about)

    shadow = Shadow(Engine(), Stuck(), SPEC, waiting=5, workers=1)
    assert len(handle(shadow)) == 40
    go.set()
    report = shadow.finish()
    assert report.dropped >= report.asked - 7
    assert any("were left out" in reason for reason in report.obstacles(POLICY))


def test_what_keeps_a_candidate_from_a_rollout() -> None:
    broken = Engine()
    broken.broken = True

    class Odd(Engine):
        def __init__(self, call: tuple[str, str]) -> None:
            super().__init__()
            self.call = call

        def generate(self, *about: Any) -> Generation:
            return Generation("", (self.call,), "stop", 1, 1, 100)

    for candidate, reason in (
        (broken, "no answer to"),
        (Engine(latency_ms=3000), "replies take 3000 ms"),
        (Odd(("no_such_tool", "{}")), "were not valid"),
        (Odd(("look_up_request", "{broken")), "were not valid"),
        (Odd(("look_up_request", "{}")), "were not valid"),
    ):
        shadow = Shadow(Engine(), candidate, SPEC, waiting=1000)
        handle(shadow)
        assert any(reason in found for found in shadow.finish().obstacles(POLICY)), reason
    shadow = Shadow(Engine(), Engine(), SPEC)
    handle(shadow, 2)
    assert "compared" in shadow.finish().obstacles(POLICY)[0]
    engine = Engine()
    with pytest.raises(ContractError, match="same_bundle"):
        Shadow(engine, engine, SPEC)


def test_a_few_slow_replies_are_enough_to_notice_and_not_all_differences_are_kept() -> None:
    class Uneven(Engine):
        def generate(self, *about: Any) -> Generation:
            reply = super().generate(*about)
            return replace(reply, latency_ms=3000 if len(self.requests) % 10 == 0 else 100)

    shadow = Shadow(Engine(), Uneven(hasty_agent), SPEC, waiting=1000, keep_differences=1)
    handle(shadow)
    report = shadow.finish()
    assert "replies take 3000 ms" in report.obstacles(POLICY)
    assert len(report.differences) == 1 < report.compared - report.same_action


def test_after_the_end_only_the_incumbent_is_asked() -> None:
    candidate = Engine()
    shadow = Shadow(Engine(), candidate, SPEC, waiting=1000)
    handle(shadow, 2)
    asked = shadow.finish().asked
    before = len(candidate.requests)
    handle(shadow, 2)
    assert (shadow.report.asked, len(candidate.requests)) == (asked, before)


@pytest.fixture
def evaluation_id(request: pytest.FixtureRequest, curator: Session, evaluator: Session) -> str:
    from test_release import evaluation_id as make

    return make.__wrapped__(curator, evaluator, None)  # type: ignore[attr-defined, no-any-return]


@pytest.fixture
def releaser(ledger: Any, policy: Any) -> Session:
    who = next(i for i in policy.identities if i.role == "releaser")
    return ledger.session(policy, who)  # type: ignore[no-any-return]


def rollout_in_steps(releaser: Session, evaluation_id: str) -> tuple[Rollout, list[float]]:
    now = [0.0]
    policy = ROLLOUT.model_copy(
        update={"latency_replies": 40, "share": 0.1, "then": (0.5,), "minimum_outcomes": 20}
    )
    pair = (bundle(), Engine()), (bundle(evaluation_id), Engine())
    made = Rollout(releaser, *pair, APPROVED, policy, lambda _: None, clock=lambda: now[0])
    made.start(approved_by="yousef")
    return made, now


def work_on(rollout: Rollout, seed: int, count: int = 800) -> tuple[set[str], set[str]]:
    """The units each bundle got."""
    mine: tuple[set[str], set[str]] = (set(), set())
    for number in range(count):
        unit = f"{seed}-{number}"
        used = rollout.bundle_for(unit)
        mine[used == rollout.candidate].add(unit)
        rollout.engine_for(unit).generate([{"role": "user", "content": "ping"}], [], Decoding())
        rollout.report_outcome(unit, used, ())
    return mine


def test_a_rollout_widens_only_after_new_outcomes(releaser: Session, evaluation_id: str) -> None:
    rollout, now = rollout_in_steps(releaser, evaluation_id)
    _, few = work_on(rollout, 1)
    assert 45 < len(few) < 120
    now[0] = 3000
    assert rollout.check() is ReleaseDecision.STAGE
    # Those already with the candidate stay there. Old outcomes do not count for the new share.
    assert all(rollout.bundle_for(unit) == rollout.candidate for unit in few)
    now[0] = 6000
    assert rollout.check() is ReleaseDecision.STAGE
    _, more = work_on(rollout, 2)
    assert 320 < len(more) < 480
    assert rollout.check() is ReleaseDecision.PROMOTE
    assert [r.reason for r in releaser.all(Release)][:2] == ["10% of the work", "50% of the work"]


def test_a_wider_share_can_still_be_withdrawn(releaser: Session, evaluation_id: str) -> None:
    rollout, now = rollout_in_steps(releaser, evaluation_id)
    work_on(rollout, 1)
    rollout.check()
    now[0] = 10_000
    assert rollout.check() is ReleaseDecision.ROLLBACK
    assert rollout.receipt is not None and "only 0 outcomes" in rollout.receipt.reason


def test_shares_must_rise() -> None:
    for then in ((0.4,), (0.6, 0.6), (1.0,)):
        with pytest.raises(ValueError):
            type(ROLLOUT)(**{**ROLLOUT.model_dump(), "share": 0.5, "then": then})
