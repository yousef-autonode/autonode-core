"""How the loop chooses between the training methods, with scripted models."""

import json
from collections.abc import Callable
from typing import Any

import pytest
from laptop import (
    NOT_HERE,
    ONCE,
    SMALL,
    Laptop,
    careless_everywhere,
    cycle,
    fails,
    skilled,
    untrained,
)

from autonode_core.continual import Always, Curated, Ending
from autonode_core.contracts import Method, Trial, TrialStatus
from autonode_core.loop import UNTRAINED, Steps
from autonode_core.policy import AccessPolicy, Use
from autonode_core.selection import TuningPolicy
from autonode_testbench.full_cycle import Desk, ReadyMade

# Choosing between the methods


def decide(desk: Desk) -> dict[str, Any]:
    desk.live([701, 702])
    chosen = Steps(desk)
    data = chosen.curate("curate", desk.freeze("missed"))
    chosen.select("select", data, chosen.maximum_compute, Always())
    [path] = desk.folder.glob("decision-*.json")
    return json.loads(path.read_text())  # type: ignore[no-any-return]


NAMES = {
    Method.SFT: "supervised",
    Method.DISTILLATION: "teacher",
    Method.SELF_DISTILLATION: "corrections",
    Method.REINFORCEMENT: "practice",
    Method.EXPLAINED_CORRECTION: "explained",
    Method.PREFERENCE: "supervised_then_preferred",
    Method.TOKEN_DISTILLATION: "word_by_word",
}


@pytest.mark.parametrize("best", list(NAMES))
def test_whichever_method_does_best_is_chosen(
    make: Callable[..., Desk], gpu: Laptop, best: Method
) -> None:
    gpu.results_in = dict.fromkeys(Method, fails(5)) | {best: skilled}
    # Being the dearest must not count against the best one.
    gpu.seconds = {best: 100}
    found = decide(make(ONCE, **SMALL))
    # Sequences that end the same way are as good and dearer.
    assert found["recipe"] == NAMES[best]


def test_every_method_learns_from_the_same_requests(make: Callable[..., Desk], gpu: Laptop) -> None:
    decide(make(ONCE, **SMALL))
    by_method = {method: (job, lesson) for method, job, lesson, _ in gpu.taught}
    practised = {case.case_id for case in by_method[Method.REINFORCEMENT][1].cases}
    assert len(practised) > 90
    for method in (Method.DISTILLATION, Method.SELF_DISTILLATION):
        wanted = next(
            a
            for a in gpu.asked
            if len(a.decodings) > 1 and bool(a.notes) == (method is Method.SELF_DISTILLATION)
        )
        assert {case.case_id for case in wanted.cases} == practised
        assert len(by_method[method][1].demonstrations) == len(practised)
    assert len(by_method[Method.SFT][1].demonstrations) == len(practised)
    # Nobody but the model that corrects itself gets the notes, and nobody the expert's answers.
    assert not by_method[Method.REINFORCEMENT][1].demonstrations
    assert not by_method[Method.DISTILLATION][1].notes
    # The sequences go on from the supervised model, which is trained once for all of them.
    methods = [method for method, *_ in gpu.taught]
    assert methods.count(Method.SFT) == 1 and methods.count(Method.REINFORCEMENT) == 3
    starts = {start for method, *_, start in gpu.taught if method is Method.REINFORCEMENT}
    assert UNTRAINED in starts and len(starts) == 3


def test_the_time_of_the_teacher_counts(make: Callable[..., Desk], gpu: Laptop) -> None:
    decision = decide(make(ONCE, **SMALL))
    used = {t["recipe"]: t["compute"] for t in decision["trials"] if t["effort"] == 1}
    assert used == {
        "supervised": 10,
        "teacher": 15,
        "corrections": 15,
        "practice": 10,
        "supervised_then_practice": 20,
        "explained": 15,
        "supervised_then_preferred": 20,
        "word_by_word": 10,
        "from_memory": 15,
        "every_lesson": 45,
    }
    assert decision["recipe"] in ("supervised", "practice")
    [selected] = [p for p in gpu.asked if p.model == "teacher" and len(p.decodings) == 1]
    assert len(selected.cases) == SMALL["qualify"]


def test_a_method_without_what_it_needs_is_left_out_with_the_reason(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    gpu.agents["teacher"] = untrained
    gpu.helped = untrained
    excluded = decide(make(ONCE, **SMALL))["excluded"]
    assert {name: why for name, why in excluded.items() if name not in NOT_HERE} == {
        "word_by_word": ["the teacher is not proven better than the incumbent"],
        "from_memory": ["corrections are not proven to help"],
        "teacher": ["the teacher is not proven better than the incumbent"],
        "corrections": ["corrections are not proven to help"],
    }


def test_a_teacher_that_may_not_see_the_work_is_never_asked(
    make: Callable[..., Desk], gpu: Laptop, policy: AccessPolicy
) -> None:
    grants = dict(policy.grants)
    grants["input.message"] = grants["input.message"] - {Use.TEACHER}
    desk = make(ONCE, **SMALL)
    desk.access = policy.model_copy(update={"grants": grants})
    assert "no permission" in decide(desk)["excluded"]["teacher"][0]
    assert not [asked for asked in gpu.asked if asked.model == "teacher"]


def test_a_method_that_breaks_does_not_end_the_others(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    gpu.results_in = dict.fromkeys(Method, skilled) | {Method.REINFORCEMENT: None}
    desk = make(ONCE, **SMALL)
    decision = decide(desk)
    assert decision["recipe"] == "supervised"
    broken = [t for t in decision["trials"] if t["recipe"] == "practice"]
    assert "out of memory" in broken[0]["obstacles"][0]
    failed = [t for t in desk.session("trainer").all(Trial) if t.status is TrialStatus.FAILED]
    assert failed and all(t.method is Method.REINFORCEMENT for t in failed)


def test_trials_at_once_give_the_same_decision(make: Callable[..., Desk], gpu: Laptop) -> None:
    gpu.results_in = dict.fromkeys(Method, fails(5)) | {Method.DISTILLATION: skilled}
    assert decide(make(ONCE, parallel_trials=5, **SMALL))["recipe"] == "teacher"
    assert max(gpu.jobs.values()) == 1


def test_tuning_gives_every_method_the_same_number_of_tries(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    pytest.importorskip("optuna")
    rules = TuningPolicy(trials=3, efforts=(0.3,), compute_per_trial=100, total_compute=1000)
    decide(make(ONCE, tuning=rules, **SMALL))
    rates = {method: set() for method in NAMES}  # type: ignore[var-annotated]
    for method, job, *_ in gpu.taught:
        rates[method].add(job.learning_rate)
    assert len(rates[Method.DISTILLATION]) == len(rates[Method.SELF_DISTILLATION]) == 3


@pytest.mark.parametrize(
    ("broken", "left_out"),
    [
        (("attempt/untrained",), {"teacher", "word_by_word", "corrections", "from_memory"}),
        (("attempt/teacher",), {"teacher", "word_by_word"}),
        (("measure/helpdesk/cycle",), set()),
    ],
)
def test_a_preparation_that_breaks_costs_only_the_methods_that_need_it(
    make: Callable[..., Desk], gpu: Laptop, broken: tuple[str, ...], left_out: set[str]
) -> None:
    gpu.broken = broken
    decision = decide(make(ONCE, **SMALL))
    assert set(decision["excluded"]) == left_out | NOT_HERE
    if left_out:
        assert decision["recipe"] in ("supervised", "practice")
    else:
        assert decision["recipe"] is None and len(decision["trials"]) == 10


def test_a_model_that_was_withdrawn_is_not_chosen_again(
    make: Callable[..., Desk], gpu: Laptop
) -> None:
    desk = make(ONCE, **SMALL)
    best = decide(desk)
    name = desk.model(best["candidate"])[0]
    ended = cycle(desk, "a drill", ReadyMade(desk, best["candidate"]))
    assert ended.ending is Ending.PROMOTE, ended.reason
    # Not a rollout this time, but a serious error in use.
    desk.engine_of(desk.in_use()).agent = careless_everywhere  # type: ignore[attr-defined]
    desk.live([703])
    assert desk.watch() is not None
    steps = Steps(desk)
    chosen = steps.select("k", Curated(dataset_id=best_dataset(desk)), 1e6, Always())
    assert chosen.candidate != best["candidate"], name


def best_dataset(desk: Desk) -> str:
    [first, *_] = [t for t in desk.session("trainer").all(Trial) if t.method is Method.SFT]
    return first.dataset_id
