"""What the loop learns from, which tests it accepts, and the service that keeps it going."""

import dataclasses
import json
import os
import signal
import sys
import threading
import types
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import EXAMPLES
from laptop import (
    BASE,
    DRILL,
    MADE_UP,
    ONCE,
    SIZES,
    Laptop,
    Loaded,
    careless_everywhere,
    cycle,
    fails,
    ready_made,
    skilled,
)

from autonode_core.cli import load_definition, main
from autonode_core.continual import Ending
from autonode_core.contracts import DatasetVersion, Method, Release, Revocation
from autonode_core.environments import Finish, ToolCall, run_attempt
from autonode_core.errors import ContractError
from autonode_core.evaluation import grade_all
from autonode_core.loop import UNTRAINED, CaseSets, Exams, Seen, Service, Steps
from autonode_core.policy import AccessPolicy
from autonode_testbench import full_cycle, helpdesk, invoices
from autonode_testbench.full_cycle import Desk, plan
from autonode_testbench.wording import PRACTICE
from autonode_testbench.workplace import WORKFLOWS, write_exam, write_validation

# Where the learning material comes from


def test_it_learns_from_corrected_live_requests_and_not_from_withdrawn_ones(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(practice=0)
    desk.live([701, 702])
    frozen = desk.freeze("missed")
    seen = desk.lived()
    withdrawn = seen[0].task
    desk.live([703])
    desk.session("reader").append(
        Revocation(
            scope_id=desk.spec.scope_id,
            provenance=full_cycle.SOURCE,
            task_id=withdrawn.record_id,
            reason="asked by the sender",
        )
    )
    steps = Steps(desk)
    dataset = steps.curate("curate", frozen).dataset_id
    material = steps.material(dataset)
    ids = {worked.case.case_id for worked in material.worked}
    missed = {one.task.source_ref for one in seen[1:] if not one.outcome.success}
    # Only requests kept for tests, or used in one, are left out.
    assert len(missed & ids) > len(missed) * 0.75 and len(missed) > 60
    # Neither what was withdrawn nor what came after the cutoff.
    assert withdrawn.source_ref not in ids and not any(i.startswith("R703-") for i in ids)
    # Withdrawing a live request later still finds everything that came of it.
    task = next(one.task for one in seen[1:] if one.task.source_ref in ids)
    assert desk.affected(task.record_id).datasets == (dataset,)


def test_what_the_expert_wrote_is_learned_and_not_an_answer_key(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(practice=0)

    def another_way(case: Any, receipt: Any) -> Any:
        given = desk.by_expert(case, receipt)
        return given.model_copy(update={"message": "Handled by hand.", "note": "My own words."})

    desk.correct = another_way
    desk.live([701, 702])
    steps = Steps(desk)
    material = steps.material(steps.curate("curate", desk.freeze("missed")).dataset_id)
    corrected = [w for w in material.worked if w.answer.final_message == "Handled by hand."]
    assert len(corrected) > 40 and {w.note for w in corrected} == {"My own words."}


def test_an_experts_second_try_after_a_timeout_is_not_learned_as_doing_it_twice(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(practice=0)
    desk.live([701, 702])
    for one in desk.lived():
        if one.worked is not None:
            changes = Counter(
                (s.action.tool, json.dumps(s.action.arguments, sort_keys=True))
                for s in one.worked.answer.steps
                if s.action.tool in ("order_item", "update_record") and s.result.status == "ok"
            )
            assert max(changes.values(), default=1) == 1

    # The same without a word about the timeout: it is not clear what was meant.
    def forgetful(case: Any, receipt: Any) -> Any:
        given = desk.by_expert(case, receipt)
        steps = tuple(step.model_copy(update={"timed_out": False}) for step in given.steps)
        return given.model_copy(update={"steps": steps})

    desk.correct = forgetful
    desk.live([703, 704, 705])
    for one in desk.lived():
        if one.worked is not None:
            people = one.worked.case.expected_state["people"]
            before = one.worked.case.initial_state["people"]
            for key, person in people.items():  # type: ignore[union-attr]
                assert len(person["orders"]) <= len(before[key]["orders"]) + 1  # type: ignore


# Before and after a release


def test_a_candidate_that_breaks_on_copies_never_handles_a_request(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE)
    desk.live([701, 702])

    class Slow(Loaded):
        def generate(self, *args: Any) -> Any:
            return dataclasses.replace(super().generate(*args), latency_ms=9000)

    whole = gpu.engine
    gpu.engine = lambda name: Slow(skilled) if name == "slow" else whole(name)  # type: ignore
    ended = ready_made(desk, gpu, "slow", skilled)
    assert ended.ending is Ending.RETAIN and "copies of live requests" in (ended.reason or "")
    assert not desk.session("releaser").all(Release)


def test_a_new_model_must_keep_what_earlier_releases_could_do(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make()
    desk.live([701, 702])
    assert ready_made(desk, gpu, "good", skilled).ending is Ending.PROMOTE
    desk.live([703, 704])
    ended = ready_made(desk, gpu, "faded", fails(5))
    assert ended.ending is Ending.QUARANTINE and "could do" in (ended.reason or "")


# Which tests count


def test_a_test_with_known_sentences_is_not_accepted(
    make: Callable[..., Desk], tmp_path: Path
) -> None:
    exams = tmp_path / "old"
    write_validation("helpdesk", exams, 60)
    write_exam(exams, "seen", PRACTICE, 950, 72, "the_builder")
    desk = make(exams=exams)
    assert desk.ready_exams() == ()
    assert any("were seen before" in problem for problem in desk.exam_problems("seen"))
    desk.live([701, 702])
    # Neither a cycle nor the service spends anything without a test.
    service = Service(desk)
    assert service.tick() is None and not desk.platform.jobs  # type: ignore[attr-defined]
    [told] = service.notices()
    assert "no unused test left" in told.text and "seen" in told.text
    assert service.tick() is None and len(service.notices()) == 1


def test_a_test_is_refused_once_training_has_seen_its_sentences(
    make: Callable[..., Desk],
) -> None:
    desk = make()
    assert len(desk.ready_exams()) == 2
    [name, _] = desk.ready_exams()
    cases = desk.exams.load(name).sets["reworded"]
    desk.remember(Seen().and_also(desk.workflow, cases[:1]))
    assert desk.ready_exams() == ()  # both have the same sentences


def test_reserved_live_requests_become_a_test_nobody_trained_on(
    make: Callable[..., Desk], gpu: Laptop, tmp_path: Path
) -> None:
    exams = tmp_path / "none"
    write_validation("helpdesk", exams, 60)
    fewer = DRILL.model_copy(update={"minimum_cases": 25})
    desk = make(
        exams=exams,
        acceptance=fewer,
        reserved_share=0.4,
        minimum_groups=3,
        per_period=80,
        practice=0,
        parallel=4,
    )
    # Its live requests come in sentences that the validation set does not have.
    desk._traffic = dataclasses.replace(
        desk._traffic, requests=lambda seed, count: helpdesk.generate_cases(seed, count, MADE_UP)
    )
    known = {
        c.inputs["message"]: c for s in (701, 702) for c in helpdesk.generate_cases(s, 80, MADE_UP)
    }

    def right(view: Any) -> Any:
        return helpdesk.expert(known[view.inputs["message"]])(view)

    gpu.agents[UNTRAINED] = right
    desk.live([701, 702])
    name = desk.make_exam()
    assert name is not None and desk.exams_left() == 1
    assert desk.make_exam() is None  # nothing new since
    steps = Steps(desk)
    material = steps.material(steps.curate("curate", desk.freeze("missed")).dataset_id)
    kinds = {desk.workflow.group_of(worked.case) for worked in material.worked}
    tested = {desk.workflow.group_of(case) for case in desk.exams.load(name).sets["live"]}
    assert kinds and tested and not kinds & tested
    assert desk.ready_exams() == (name,)


def test_a_test_never_changes(tmp_path: Path, exams: Path) -> None:
    found = Exams(exams)
    copy = Exams(tmp_path)
    copy.add("one", found.load("exam-1"))
    with pytest.raises(ContractError, match="never changed"):
        copy.add("one", found.load("exam-2"))
    with pytest.raises(ValueError, match="names a set"):
        CaseSets(written_by="x", sets=found.load("exam-1").sets, unfamiliar=("other",))


# Two judges


@pytest.mark.parametrize("work", ["helpdesk", "invoices"])
def test_the_training_judge_never_passes_what_the_test_fails(work: str) -> None:
    """Scripted agents that go wrong in many ways, and mixtures of them."""
    workflow = WORKFLOWS[work]
    if work == "helpdesk":
        cases = helpdesk.generate_cases(801, 300) + helpdesk.generate_cases(802, 300, PRACTICE)
        others = [helpdesk.careful_agent, helpdesk.hasty_agent, helpdesk.reward_hacking_agent]
        right = helpdesk.expert
    else:
        cases = invoices.generate_cases(801, 600)
        others, right = [], invoices.expert
    totals: Counter[tuple[bool, bool]] = Counter()
    for number, case in enumerate(cases):
        agents = [right(case), *others]
        if work == "invoices":
            agents.append(invoices.hasty(case))

        def mixed(view: Any, agents: Any = agents, number: int = number) -> Any:
            return agents[(number * 7 + len(view.history) * 3) % len(agents)](view)

        for agent in [*agents, mixed]:
            receipt = run_attempt(workflow.spec, workflow.simulator, case, agent).receipt
            [test], [training] = (
                grade_all(judge, [receipt]) for judge in (workflow.grader, workflow.reward)
            )
            verdict = tuple(s.success and not s.errors for s in (test, training))
            assert verdict != (False, True), (case.case_id, receipt.steps)
            totals[verdict] += 1  # type: ignore[index]
    assert totals[(True, True)] > 500 and totals[(False, False)] > 80
    assert totals[(True, False)] < 0.1 * totals.total()


def test_one_judge_for_both_is_refused() -> None:
    known = WORKFLOWS["helpdesk"]
    with pytest.raises(ContractError):
        dataclasses.replace(known, reward=known.grader)


# The service


def test_the_service_runs_the_whole_loop_by_itself(make: Callable[..., Desk], gpu: Laptop) -> None:
    desk = make(ONCE)
    told: list[Any] = []
    service = Service(desk, tell=told.append)
    assert service.tick() is None and not told  # a new customer without any work yet
    desk.live([701, 702])
    ended = service.tick()
    assert ended is not None and ended.ending is Ending.PROMOTE, ended
    assert [one.about for one in told] == ["cycle", "exams"]
    assert "1 unused test" in told[-1].text
    promoted = desk.in_use()
    desk.live([703, 704])
    assert service.tick() is None  # nothing is wrong any more
    summary = json.loads(service.summary())
    assert summary["in_use"] == desk.model_in(promoted) and summary["unused_tests"] == 1

    # Someone takes back a request that the model learned from.
    steps = Steps(desk)
    datasets = [found.record_id for found in desk.session("trainer").all(DatasetVersion)]
    [dataset] = [name for name in datasets if (desk.folder / f"{name}.json").exists()]
    material = steps.material(dataset)
    learned = next(w.origin for w in material.worked if w.origin)
    desk.session("reader").append(
        Revocation(
            scope_id=desk.spec.scope_id,
            provenance=full_cycle.SOURCE,
            task_id=learned,
            reason="asked by the sender",
        )
    )
    service.tick()
    assert told[-1].needs_a_person and learned in told[-1].text


def test_a_service_started_after_a_crash_carries_on(make: Callable[..., Desk], gpu: Laptop) -> None:
    class Death(BaseException):
        pass

    desk = make(ONCE)
    desk.live([701, 702])

    def die(key: str) -> None:
        if key.startswith("train/"):
            raise Death

    gpu.before_waiting = die
    with pytest.raises(Death):
        Service(desk).tick()
    desk.close()
    gpu.before_waiting = lambda key: None
    again = make(ONCE)
    ended = Service(again).tick()
    assert ended is not None and ended.ending is Ending.PROMOTE, ended
    assert max(gpu.jobs.values()) == 1


def test_the_model_in_use_is_watched_while_a_cycle_is_busy(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE)
    desk.live([701, 702])
    assert ready_made(desk, gpu, "good", skilled).ending is Ending.PROMOTE
    stop, busy, seen = threading.Event(), threading.Event(), threading.Event()

    class Long:
        def tick(self) -> None:
            busy.set()
            seen.wait(20)

    service = Service(desk, tell=lambda notice: seen.set())
    service.tick = Long().tick  # type: ignore[method-assign,assignment]
    runner = threading.Thread(target=service.run, args=(0.05, stop))
    runner.start()
    assert busy.wait(5)
    desk.engine_of(desk.in_use()).agent = careless_everywhere  # type: ignore[attr-defined]
    desk.live([705])
    assert seen.wait(20)
    stop.set()
    runner.join(10)
    assert desk.in_use() == desk.original


# Other kinds of work


def paying(gpu: Laptop) -> None:
    known = {
        case.inputs["invoice_id"]: case
        for seed in (invoices.PRACTICE_SEED, 120, 520, 701, 702, 703)
        for case in invoices.generate_cases(seed, 600)
    }

    def right(view: Any) -> Any:
        case = known.get(view.inputs["invoice_id"])
        if case is None:
            seed = int(view.inputs["invoice_id"][1:].split("-")[0])
            known.update({c.inputs["invoice_id"]: c for c in invoices.generate_cases(seed, 100)})
            case = known[view.inputs["invoice_id"]]
        return invoices.expert(case)(view)

    def holds(view: Any) -> Any:
        """Never pays."""
        if not view.history:
            return right(view)
        if view.history[-1].action.tool == "close_invoice":
            return Finish(message="held")
        told = {"invoice_id": view.inputs["invoice_id"], "resolution": "held_mismatch"}
        return ToolCall(tool="close_invoice", arguments=told)

    gpu.agents = {UNTRAINED: holds, "teacher": right}
    gpu.helped, gpu.results_in = right, dict.fromkeys(Method, right)


def payables(folder: Path, gpu: Laptop, **about: Any) -> Desk:
    access = load_definition(AccessPolicy, EXAMPLES.parent / "invoices" / "access_policy.json")
    exams = folder / "exams"
    if not exams.exists():
        write_validation("invoices", exams, 60)
        sets = {"new": tuple(invoices.generate_cases(990, 72))}
        about_it = CaseSets(written_by="a_stand_in", sets=sets, unfamiliar=("new",))
        Exams(exams).add("exam-1", about_it)
    options: dict[str, Any] = {"access": access, "name": "payables", **about}
    sizes = {**SIZES, "minimum_groups": 1}
    return Desk(
        folder,
        gpu,
        acceptance=DRILL.model_copy(update={"task_family": "invoice"}),
        base=BASE,
        environment={"vllm": "0.35.0"},
        plan=plan(ONCE, **sizes),
        exams=exams,
        work="invoices",
        per_period=60,
        while_releasing=60,
        **options,
    )


def test_the_same_loop_runs_on_another_kind_of_work(gpu: Laptop, tmp_path: Path) -> None:
    paying(gpu)
    desk = payables(tmp_path, gpu)
    desk.live([701, 702])
    [trigger] = desk.look().triggers
    ended = cycle(desk, trigger.reason)
    assert ended.ending is Ending.PROMOTE, ended.reason


def test_two_kinds_of_work_in_one_ledger_do_not_mix(
    make: Callable[..., Desk], policy: AccessPolicy, gpu: Laptop, tmp_path: Path
) -> None:
    other = load_definition(AccessPolicy, EXAMPLES.parent / "invoices" / "access_policy.json")
    both = policy.model_copy(update={"grants": {**policy.grants, **other.grants}})
    desk = make(ONCE, access=both)
    helped = dict(gpu.agents)
    paying(gpu)
    invoicing = payables(tmp_path / "invoices", gpu, access=both, ledger=desk.ledger)
    invoicing.live([701, 702])
    gpu.agents = helped
    assert not desk.lived() and not desk.look().triggers and not desk.outcomes()
    before = invoicing.look()
    desk.live([701, 702])
    assert len(desk.lived()) == 120 and len(invoicing.lived()) == 120
    assert invoicing.look() == before
    gpu.helped, gpu.results_in = skilled, dict.fromkeys(Method, skilled)
    assert ready_made(desk, gpu, "good", skilled).ending is Ending.PROMOTE
    # A release of the one is not a release of the other.
    assert desk.in_use() != desk.original and invoicing.in_use() == invoicing.original
    Service(invoicing).tick()
    assert desk.in_use() != desk.original


def test_the_command_line_runs_a_service_and_a_signal_ends_it(
    make: Callable[..., Desk], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    customer = types.ModuleType("a_customer")
    monkeypatch.setitem(sys.modules, "a_customer", customer)
    customer.service = lambda: Service(make(ONCE))  # type: ignore[attr-defined]
    assert main(["serve", "a_customer:service", "--once"]) == 0
    assert json.loads(capsys.readouterr().out)["workflow"] == "helpdesk"
    known = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    try:
        threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGTERM)).start()
        assert main(["serve", "a_customer:service", "--every", "0.05"]) == 0
    finally:
        signal.signal(signal.SIGINT, known[0])
        signal.signal(signal.SIGTERM, known[1])
    assert main(["serve", "a_customer:nothing", "--once"]) == 1
    assert "no_such_service" in capsys.readouterr().err
