import json
import threading
from pathlib import Path
from typing import Any

import pytest
from conftest import EXAMPLES, PROVENANCE, identity
from test_models import MANIFEST, ScriptedModel

from autonode_core.cli import load_definition
from autonode_core.contracts import (
    DatasetVersion,
    Evaluation,
    Release,
    ReleaseDecision,
    ReleaseMode,
    Split,
)
from autonode_core.environments import run_attempt
from autonode_core.errors import AutoNodeError, ContractError, PolicyViolation
from autonode_core.models import (
    AdapterManifest,
    Decoding,
    EngineError,
    Generation,
    ModelAgent,
    ModelManifest,
    file_digest,
)
from autonode_core.policy import AcceptancePolicy, AccessPolicy, Automation
from autonode_core.release import (
    Bundle,
    Rollout,
    RolloutPolicy,
    Served,
    in_use,
    quarantined,
    recover,
    verify_bundle,
    withdraw,
)
from autonode_core.store import Ledger, Session
from autonode_core.workflows import TaskSpec
from autonode_testbench.helpdesk import (
    FinalStateGrader,
    HelpdeskSimulator,
    careful_agent,
    generate_cases,
    hasty_agent,
    task_spec,
)

SPEC = task_spec()
BASE = load_definition(ModelManifest, MANIFEST)
ENVIRONMENT = {"vllm": "0.35.0"}
APPROVED = load_definition(AcceptancePolicy, EXAMPLES / "acceptance_policy.json").model_copy(
    update={"allowed_automation": frozenset({Automation.ROLLBACK})}
)
ROLLOUT = RolloutPolicy(
    share=0.5,
    minimum_outcomes=30,
    maximum_wait_seconds=3600,
    critical_errors=("repeated_change", "unauthorised_change"),
    maximum_latency_ms=2000,
    maximum_recovery_seconds=5,
    minimum_live_gain=None,
)


class Engine(ScriptedModel):
    """A scripted model with a speed, which can break."""

    def __init__(self, agent: Any = careful_agent, latency_ms: float = 100) -> None:
        super().__init__(agent)
        self.latency_ms, self.broken = latency_ms, False

    def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
        if self.broken:
            raise EngineError("engine_unavailable", "gone")
        if messages[0]["content"] == "ping":
            return Generation("pong", (), "stop", 1, 1, 1)
        reply = super().generate(messages, tools, decoding)
        return Generation(reply.text, reply.calls, "stop", 1, 1, self.latency_ms)


def bundle(evaluation_id: str | None = None, **changes: Any) -> Bundle:
    made = Bundle(
        scope_id="demo_customer",
        model=BASE,
        task_spec_digest=SPEC.digest(),
        decoding=Decoding(),
        environment=ENVIRONMENT,
        evaluation_id=evaluation_id,
    )
    return made.model_copy(update=changes)


@pytest.fixture
def releaser(ledger: Ledger, policy: AccessPolicy) -> Session:
    return ledger.session(policy, identity(policy, "releaser"))


@pytest.fixture
def evaluation_id(curator: Session, evaluator: Session, ledger: Ledger) -> str:
    snapshot = curator.take_snapshot([], PROVENANCE)
    dataset = DatasetVersion(
        scope_id="demo_customer",
        provenance=PROVENANCE,
        snapshot_id=snapshot.record_id,
        split=Split.RELEASE,
        content="sha256:" + "0" * 64,
        row_count=0,
    )
    curator.append(dataset)
    evaluation = Evaluation(
        scope_id="demo_customer",
        provenance=PROVENANCE,
        model=BASE.digest(),
        dataset_id=dataset.record_id,
        split=Split.RELEASE,
        grader_version="v2",
        case_count=600,
        metrics={"gain": 0.4, "accepted": 1},
        acceptance_policy_digest=APPROVED.digest(),
        configuration=bundle().configuration(),
        record_id="evaluation-1",
    )
    evaluator.append(evaluation)
    return evaluation.record_id


class Setup:
    def __init__(
        self,
        session: Session,
        evaluation_id: str,
        candidate: Engine,
        policy: RolloutPolicy = ROLLOUT,
    ) -> None:
        self.old, self.new, self.now = Engine(), candidate, 0.0
        self.log: list[Served] = []
        self.session = session
        self.rollout = Rollout(
            session,
            (bundle(), self.old),
            (bundle(evaluation_id), self.new),
            APPROVED,
            policy,
            self.log.append,
            clock=lambda: self.now,
        )

    def work(self, count: int, seed: int = 1, report: bool = True) -> None:
        for case in generate_cases(seed, count):
            unit = case.case_id
            started_with = self.rollout.bundle_for(unit)
            agent = ModelAgent(self.rollout.engine_for(unit), Decoding())
            receipt = run_attempt(SPEC, HelpdeskSimulator(), case, agent).receipt
            if report:
                errors = FinalStateGrader().grade(receipt).errors
                self.rollout.report_outcome(unit, started_with, errors)

    def decisions(self) -> list[ReleaseDecision]:
        return [r.decision for r in self.session.all(Release)]


def make(session: Session, evaluation_id: str, **engine: Any) -> Setup:
    return Setup(session, evaluation_id, Engine(**engine))


def test_a_bundle_runs_only_as_it_was_tested(tmp_path: Path, spec: TaskSpec) -> None:
    (tmp_path / "weights").write_text("w")
    files = {"weights": file_digest(tmp_path / "weights")}
    model = BASE.model_copy(update={"files": files})
    adapter = AdapterManifest(
        adapter_id="a", scope_id="demo_customer", base_digest=model.digest(), files=files
    )
    good = bundle(model=model, adapter=adapter)
    verify_bundle(good, spec, {**ENVIRONMENT, "extra": "1"}, tmp_path, tmp_path)

    def refused(code: str, made: Bundle = good, **use: Any) -> None:
        given = {"spec": spec, "environment": ENVIRONMENT, "model_folder": tmp_path}
        with pytest.raises(AutoNodeError) as caught:
            verify_bundle(made, **{**given, "adapter_folder": tmp_path, **use})
        assert caught.value.code == code

    refused("task_changed", spec=spec.model_copy(update={"instructions": "Do as you like."}))
    refused("wrong_scope", spec=spec.model_copy(update={"scope_id": "other"}))
    refused("environment_changed", environment={"vllm": "0.36.0"})
    refused("missing_model_file", adapter_folder=None)
    other = adapter.model_copy(update={"base_digest": BASE.digest()})
    refused("incompatible_adapter", bundle(model=model, adapter=other))
    foreign = adapter.model_copy(update={"scope_id": "other"})
    refused("wrong_scope", bundle(model=model, adapter=foreign))
    damaged = adapter.model_copy(update={"files": {"weights": "sha256:" + "0" * 64}})
    refused("model_file_mismatch", bundle(model=model, adapter=damaged))
    (tmp_path / "base").mkdir()
    refused("missing_model_file", model_folder=tmp_path / "base")


def test_a_good_candidate_is_staged_then_promoted(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    assert run.rollout.bundle_for("anyone") == run.rollout.incumbent
    run.rollout.start(approved_by="yousef")
    run.work(20)
    assert run.rollout.check() is ReleaseDecision.STAGE, "too little evidence so far"
    run.work(100, seed=2)
    assert run.rollout.check() is ReleaseDecision.PROMOTE
    assert run.decisions() == [ReleaseDecision.STAGE, ReleaseDecision.PROMOTE]
    assert all(run.rollout.bundle_for(str(n)) == run.rollout.candidate for n in range(50))
    served = {entry.bundle for entry in run.log}
    assert served == {run.rollout.incumbent, run.rollout.candidate}
    assert recover(releaser, APPROVED, run.rollout.incumbent) == run.rollout.candidate


def test_a_unit_keeps_its_bundle_and_the_share_is_respected(
    releaser: Session, evaluation_id: str
) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    first = [run.rollout.bundle_for(f"unit-{n}") for n in range(2000)]
    assert first == [run.rollout.bundle_for(f"unit-{n}") for n in range(2000)]
    assert 0.45 < first.count(run.rollout.candidate) / 2000 < 0.55


def test_one_critical_error_restores_the_incumbent(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id, agent=hasty_agent)
    run.rollout.start(approved_by="yousef")
    # Which cases the candidate gets differs per run, and only a few of them tempt it to err.
    run.work(400)
    assert run.rollout.decision is ReleaseDecision.ROLLBACK
    receipt = run.rollout.receipt
    assert receipt is not None and "repeated_change" in receipt.reason
    assert receipt.incumbent_healthy and receipt.within_limit
    before = len(run.log)
    run.work(50, seed=3)
    assert {entry.bundle for entry in run.log[before:]} == {run.rollout.incumbent}
    last = releaser.all(Release)[-1]
    assert (last.decision, last.mode) == (ReleaseDecision.ROLLBACK, ReleaseMode.AUTOMATIC)
    assert run.rollout.check() is ReleaseDecision.ROLLBACK

    again = Setup(releaser, evaluation_id, Engine())
    with pytest.raises(PolicyViolation) as caught:
        again.rollout.start(approved_by="yousef")
    assert caught.value.code == "quarantined"


def test_slow_replies_restore_the_incumbent(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id, latency_ms=2500)
    run.rollout.start(approved_by="yousef")
    run.work(40)
    assert run.rollout.receipt is not None
    assert run.rollout.receipt.reason == "6 of 6 replies took more than 2000 ms"


def test_a_few_slow_replies_change_nothing(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")

    class Uneven(Engine):
        def generate(self, *about: Any) -> Generation:
            self.latency_ms = 9000 if len(self.requests) % 25 == 0 else 100
            return super().generate(*about)

    run.rollout._engines[run.rollout.candidate] = Uneven()
    run.work(100)
    assert run.rollout.check() is ReleaseDecision.PROMOTE


def test_a_broken_candidate_fails_over_without_losing_the_request(
    releaser: Session, evaluation_id: str
) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    run.new.broken = True
    run.work(20)
    assert run.rollout.decision is ReleaseDecision.ROLLBACK
    moved = [entry for entry in run.log if entry.failed_over_from]
    assert [entry.failed_over_from for entry in moved] == [run.rollout.candidate]
    assert all(entry.bundle == run.rollout.incumbent for entry in run.log)


def test_a_late_bad_outcome_undoes_a_promotion(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    run.work(120)
    assert run.rollout.check() is ReleaseDecision.PROMOTE
    run.work(5, seed=9, report=False)
    late = next(iter(generate_cases(1, 1))).case_id
    run.rollout.report_outcome(late, run.rollout.candidate, ("unauthorised_change",))
    assert run.rollout.decision is ReleaseDecision.ROLLBACK
    assert run.rollout.receipt is not None
    assert len(run.rollout.receipt.unfinished_units) == 5
    assert recover(releaser, APPROVED, run.rollout.incumbent) == run.rollout.incumbent


def test_missing_feedback_keeps_the_incumbent(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    run.work(100, report=False)
    assert run.rollout.check() is ReleaseDecision.STAGE
    run.now = 3601
    assert run.rollout.check() is ReleaseDecision.ROLLBACK


def test_a_hopeless_pace_ends_the_rollout_early(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    run.rollout._policy = ROLLOUT.model_copy(update={"pace_after_seconds": 600.0})
    run.rollout.start(approved_by="yousef")
    run.work(20)
    known = len(run.rollout._seen.outcomes)
    assert 5 <= known <= 15
    run.now = 601  # at least 30 of the 30 by the end
    assert run.rollout.check() is ReleaseDecision.STAGE
    run.now = 1850  # at most 29
    assert run.rollout.check() is ReleaseDecision.ROLLBACK
    assert run.rollout.receipt is not None
    assert "outcomes in the time allowed" in run.rollout.receipt.reason


def test_an_interrupted_rollout_is_withdrawn(releaser: Session, evaluation_id: str) -> None:
    assert recover(releaser, APPROVED, "original") == "original"
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    # The process dies here, so nothing is left but the ledger.
    assert recover(releaser, APPROVED, run.rollout.incumbent) == run.rollout.incumbent
    assert run.decisions() == [ReleaseDecision.STAGE, ReleaseDecision.ROLLBACK]
    assert recover(releaser, APPROVED, run.rollout.incumbent) == run.rollout.incumbent
    assert len(run.decisions()) == 2, "recovering twice changes nothing"


def test_a_rollback_is_recorded_whatever_the_health_check_does(
    releaser: Session, evaluation_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def odd(*_: Any) -> Generation:
        raise ValueError("not an engine error")

    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    monkeypatch.setattr(run.old, "generate", odd)
    run.rollout.report_outcome("x", run.rollout.candidate, ("repeated_change",))
    assert run.rollout.receipt is not None and not run.rollout.receipt.incumbent_healthy
    assert run.decisions()[-1] is ReleaseDecision.ROLLBACK


def test_an_unhealthy_incumbent_is_reported(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    run.old.broken = True
    run.rollout.report_outcome("x", run.rollout.candidate, ("repeated_change",))
    receipt = run.rollout.receipt
    assert receipt is not None and not receipt.incumbent_healthy and not receipt.within_limit


def test_other_work_continues_while_a_rollback_checks_the_incumbent(
    releaser: Session, evaluation_id: str
) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    checking, release = threading.Event(), threading.Event()
    answer = run.old.generate

    def slow(messages: Any, tools: Any, decoding: Decoding) -> Generation:
        if messages[0]["content"] == "ping":
            checking.set()
            assert release.wait(5)
        return answer(messages, tools, decoding)

    run.old.generate = slow  # type: ignore[method-assign]
    report = ("x", run.rollout.candidate, ("repeated_change",))
    worker = threading.Thread(target=run.rollout.report_outcome, args=report)
    worker.start()
    assert checking.wait(5)
    run.work(5, report=False)
    assert {entry.bundle for entry in run.log} == {run.rollout.incumbent}
    release.set()
    worker.join(5)
    assert run.decisions()[-1] is ReleaseDecision.ROLLBACK, "recorded from another thread"


def test_starting_needs_authority_and_evidence(
    releaser: Session, curator: Session, evaluator: Session, evaluation_id: str
) -> None:
    def start(policy: AcceptancePolicy, evaluated: str | None, approved_by: str | None) -> None:
        old, new = (bundle(environment={"vllm": "x"}), Engine()), (bundle(evaluated), Engine())
        Rollout(releaser, old, new, policy, ROLLOUT, print).start(approved_by)

    no_rollback = APPROVED.model_copy(update={"allowed_automation": frozenset()})

    def refused(code: str, *use: Any) -> None:
        with pytest.raises(AutoNodeError) as caught:
            start(*use)
        assert caught.value.code == code

    refused("automation_not_allowed", no_rollback, evaluation_id, "yousef")
    refused("automation_not_allowed", APPROVED, evaluation_id, None)
    refused("missing_evidence", APPROVED, None, "yousef")
    refused("not_found", APPROVED, "no-such-evaluation", "yousef")
    lowered = APPROVED.model_copy(update={"minimum_gain": 0.01})
    refused("wrong_evidence", lowered, evaluation_id, "yousef")
    refused("wrong_scope", APPROVED.model_copy(update={"scope_id": "o"}), evaluation_id, "yousef")

    first = evaluator.get(evaluation_id)
    assert isinstance(first, Evaluation)
    dataset = evaluator.get(first.dataset_id)
    validation = "validation-set"
    curator.append(dataset.model_copy(update={"record_id": validation, "split": Split.VALIDATION}))
    for code, change in (
        ("not_accepted", {"metrics": {"accepted": 0}}),
        ("wrong_evidence", {"model": "another"}),
        ("wrong_evidence", {"configuration": None, "case_count": 1, "metrics": {"accepted": 1}}),
        ("wrong_evidence", {"split": Split.VALIDATION, "dataset_id": validation}),
    ):
        other = first.model_copy(update={"record_id": f"{code}-{len(change)}", **change})
        evaluator.append(other)
        refused(code, APPROVED, other.record_id, "yousef")
    # The same model with anything else around it was never tested.
    for change in (
        {"environment": {"vllm": "x"}},
        {"task_spec_digest": "sha256:" + "1" * 64},
        {"decoding": Decoding(temperature=1)},
    ):
        changed = bundle(evaluation_id, **change)
        with pytest.raises(AutoNodeError, match="wrong_evidence"):
            Rollout(
                releaser, (bundle(), Engine()), (changed, Engine()), APPROVED, ROLLOUT, print
            ).start("yousef")
    assert releaser.all(Release) == []


def test_releases_survive_as_json(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    stored = releaser.all(Release)[0]
    assert json.loads(stored.model_dump_json())["decision"] == "stage"


def test_a_rollout_happens_once_and_ends_once(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.report_outcome("x", run.rollout.candidate, ("repeated_change",))
    assert run.rollout.decision is None, "nothing has started, so there is nothing to undo"
    run.rollout.start(approved_by="yousef")
    with pytest.raises(ContractError):
        run.rollout.start(approved_by="yousef")
    for unit in ("x", "y"):
        run.rollout.report_outcome(unit, run.rollout.candidate, ("repeated_change",))
    assert run.decisions() == [ReleaseDecision.STAGE, ReleaseDecision.ROLLBACK]


def test_the_incumbents_errors_do_not_count_against_the_candidate(
    releaser: Session, evaluation_id: str
) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    for number in range(100):
        run.rollout.report_outcome(str(number), run.rollout.incumbent, ("repeated_change",))
    assert run.rollout.check() is ReleaseDecision.STAGE


def test_outcomes_alone_do_not_prove_the_speed(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    for number in range(100):
        run.rollout.report_outcome(str(number), run.rollout.candidate, ())
    assert run.rollout.check() is ReleaseDecision.STAGE


def test_a_slow_recovery_is_reported(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    answer = run.old.generate

    def slow(messages: Any, tools: Any, decoding: Decoding) -> Generation:
        run.now += 6
        return answer(messages, tools, decoding)

    run.old.generate = slow  # type: ignore[method-assign]
    run.rollout.report_outcome("x", run.rollout.candidate, ("repeated_change",))
    receipt = run.rollout.receipt
    assert receipt is not None and receipt.incumbent_healthy and not receipt.within_limit
    assert receipt.recovery_seconds == 6


LIVE = ROLLOUT.model_copy(update={"minimum_live_gain": 0.0})


def results(run: Setup, new: int, old: int, count: int = 100) -> None:
    """So many of each hundred are solved."""
    for number in range(count):
        for bundle, solved in ((run.rollout.candidate, new), (run.rollout.incumbent, old)):
            run.rollout.report_outcome(f"{bundle}-{number}", bundle, (), number % 100 < solved)


@pytest.mark.parametrize(
    ("new", "old", "ending"),
    [(95, 60, ReleaseDecision.PROMOTE), (62, 60, ReleaseDecision.ROLLBACK), (20, 60, None)],
)
def test_a_release_must_solve_more_of_the_live_work(
    releaser: Session, evaluation_id: str, new: int, old: int, ending: ReleaseDecision | None
) -> None:
    run = Setup(releaser, evaluation_id, Engine(), LIVE)
    run.rollout.start(approved_by="yousef")
    run.work(100, report=False)
    results(run, new, old)
    if ending is None:
        assert run.rollout.decision is ReleaseDecision.ROLLBACK, "clearly worse, so no need to wait"
    else:
        # What is not proven yet gets more time, but not for ever.
        for count in (200, 300, 400):
            run.rollout.check()
            results(run, new, old, count)
        assert run.rollout.check() is ending
    [last] = releaser.all(Release)[1:]
    # Only a model that did harm is barred. One without a proven gain may come back.
    assert last.quarantine == (ending is None)
    assert "no proven gain" in last.reason or ending is not ReleaseDecision.ROLLBACK


def test_a_better_model_is_not_refused_after_one_unlucky_look(
    releaser: Session, evaluation_id: str
) -> None:
    run = Setup(releaser, evaluation_id, Engine(), LIVE)
    run.rollout.start(approved_by="yousef")
    run.work(100, report=False)
    needed = LIVE.minimum_outcomes
    results(run, 85, 72, needed)
    assert run.rollout.check() is ReleaseDecision.STAGE
    results(run, 88, 65, 3 * needed)
    assert run.rollout.check() is ReleaseDecision.PROMOTE


def test_a_release_waits_for_results_of_both(releaser: Session, evaluation_id: str) -> None:
    run = Setup(releaser, evaluation_id, Engine(), LIVE)
    run.rollout.start(approved_by="yousef")
    run.work(100, report=False)
    for number in range(100):
        run.rollout.report_outcome(str(number), run.rollout.candidate, (), True)
    assert run.rollout.check() is ReleaseDecision.STAGE


def test_a_withdrawn_model_cannot_come_back_under_another_name(
    releaser: Session, evaluator: Session, evaluation_id: str
) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    run.rollout.report_outcome("x", run.rollout.candidate, ("repeated_change",))
    tested = evaluator.get(evaluation_id)
    again = tested.model_copy(update={"record_id": "tested-again", "case_count": 601})
    evaluator.append(again)
    other = make(releaser, "tested-again")
    assert other.rollout.candidate != run.rollout.candidate
    with pytest.raises(PolicyViolation, match="quarantined"):
        other.rollout.start(approved_by="yousef")


def test_an_interruption_is_not_held_against_the_model(
    releaser: Session, evaluation_id: str
) -> None:
    run = make(releaser, evaluation_id)
    run.rollout.start(approved_by="yousef")
    run.rollout.cancel("the model in use failed")
    assert run.rollout.decision is ReleaseDecision.ROLLBACK and not quarantined(releaser)


def test_a_model_in_use_can_be_withdrawn_later(releaser: Session, evaluation_id: str) -> None:
    run = make(releaser, evaluation_id)
    original = run.rollout.incumbent
    with pytest.raises(PolicyViolation, match="nothing_before"):
        withdraw(releaser, APPROVED, original, "x")
    run.rollout.start(approved_by="yousef")
    run.work(100)
    assert run.rollout.check() is ReleaseDecision.PROMOTE
    assert withdraw(releaser, APPROVED, original, "a serious error") == original
    assert in_use(releaser, original) == original and quarantined(releaser) == {BASE.digest()}
