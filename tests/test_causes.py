"""Faults planted on purpose have to be traced to the right cause, among noise, and nothing may be
blamed when nothing helps."""

import json
import random
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from autonode_core.environments import Case, Receipt
from autonode_core.evaluation import CaseScore
from autonode_core.loop import Worked, Workflow
from autonode_core.loop.platform import Asked
from autonode_core.loop.retries import Retries, example_for, records_of
from autonode_core.models import Decoding, Generation
from autonode_core.selection import (
    Cause,
    CausePolicy,
    DiagnosisPolicy,
    Failure,
    Finding,
    NextStep,
    Repair,
    Suspect,
    diagnose,
    find_causes,
    more_often,
    summarize,
)
from autonode_testbench import invoices
from autonode_testbench.practice import worked_by_expert
from autonode_testbench.workplace import WORKFLOWS

ADVICE = Repair(name="clearer", advice="Compare the quantity and the price, each by itself.")
S = Suspect


def calculation(one: Worked) -> str:
    return invoices._facts(one.case)[0]


class WrongReplies(invoices.InvoiceSimulator):
    """Shows one piece fewer than was ordered."""

    revision = "invoices-wrong"

    def call(self, state: Any, tool: str, arguments: Any) -> Any:
        found = super().call(state, tool, arguments)
        return {**found, "quantity": found["quantity"] - 1} if tool == "look_up_order" else found


class WrongGrader(invoices.InvoiceGrader):
    """Somebody mixed up two of the answers."""

    version = "invoices.wrong"

    def grade(self, receipt: Receipt) -> CaseScore:
        return super().grade(receipt).model_copy(update={"success": False})


class Planted:
    """Works like an expert, as long as it is given what it lacks. It believes what the tools say.

    With what it needs it is right 92 times in 100, and without it 6 times in 100.
    """

    def __init__(self, lacks: set[Suspect], cases: dict[str, Case], lucky: float = 0.06) -> None:
        self.lacks, self.cases, self.lucky = lacks, cases, lucky

    def _given(self, told: str, case: Case) -> set[Suspect]:
        ((_, invoice),) = case.initial_state["invoices"].items()  # type: ignore[union-attr]
        found = {
            S.LOOK_UP: f'look_up_order({{"order_id": "{invoice["order_id"]}"}}) gives',  # type: ignore
            S.ARITHMETIC: f"Total: {invoice['quantity'] * invoice['unit_price']}",  # type: ignore
            S.SKILL: "This is how an expert handled another request",
            S.INSTRUCTION: ADVICE.advice,
        }
        return {suspect for suspect, sign in found.items() if sign in told}

    def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
        told, inputs = messages[0]["content"], messages[1]["content"]
        case = self.cases[inputs.split("\n")[0].split(": ")[1]]
        replies = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        missing = self.lacks - self._given(told, case)
        if S.NO_ANSWER in missing and not any(r["status"] == "timeout" for r in replies):
            missing.remove(S.NO_ANSWER)
        rng = random.Random(f"{decoding.seed} {case.case_id} {told}")
        right = rng.random() < (self.lucky if missing else 0.92)
        return self._next(case, replies, messages, right, S.NO_ANSWER in missing)

    def _next(
        self, case: Case, replies: list[Any], messages: Any, right: bool, gives_up: bool
    ) -> Generation:
        own: dict[str, Any] = {"invoice_id": next(iter(case.initial_state["invoices"]))}  # type: ignore
        done = [
            call["function"]["name"]
            for message in messages
            for call in message.get("tool_calls", [])
        ]

        def say(tool: str, arguments: dict[str, Any]) -> Generation:
            return Generation("", ((tool, json.dumps(arguments)),), "tool_calls", 1, 1, 1.0)

        if not done:
            return say("look_up_invoice", own)
        invoice = replies[0]["result"]
        if len(done) == 1:
            return say("look_up_order", {"order_id": invoice["order_id"]})
        payments = {"supplier_id": invoice["supplier_id"]}
        if len(done) == 2:
            return say("list_payments", payments)
        order = replies[1]["result"]
        if any(order[k] != invoice[k] for k in ("quantity", "unit_price")):
            answer = "held_mismatch"
        elif any(one["number"] == invoice["number"] for one in replies[2]["result"]):
            answer = "held_duplicate"
        elif invoice["quantity"] * invoice["unit_price"] > invoices.LIMIT:
            answer = "held_approval"
        else:
            answer = "paid"
        if not right:
            answer = "held_duplicate" if answer != "held_duplicate" else "held_mismatch"
        last = replies[-1]
        if "close_invoice" in done:
            if last["status"] == "timeout":
                return say("close_invoice", {**own, "resolution": answer})
            return Generation("Closed.", (), "stop", 1, 1, 1.0)
        if answer == "paid":
            if gives_up and not right:
                return say("close_invoice", {**own, "resolution": "held_mismatch"})
            paid = (
                sum(one["number"] == invoice["number"] for one in last["result"] or [])
                if (done[-1] == "list_payments" and isinstance(last["result"], list))
                else 0
            )
            if last["status"] == "timeout":
                return say("list_payments", payments)
            if not paid and done[-1] == "list_payments":
                return say("pay_invoice", own)
        return say("close_invoice", {**own, "resolution": answer})


@cache
def _worked(seed: int, count: int) -> tuple[Worked, ...]:
    return tuple(worked_by_expert(invoices.INVOICES, invoices.generate_cases(seed, count)))


def _traced(
    lacks: set[Suspect],
    kinds: set[str],
    count: int = 12,
    lucky: float = 0.06,
    faults: bool = False,
    **other: Any,
) -> list[Finding]:
    workflow: Workflow = replace(WORKFLOWS["invoices"], calculation=calculation, **other)
    pool = [w for w in _worked(31, 400) if kinds & set(w.case.slices)]
    chosen = [w for w in pool if bool(w.case.faults) is faults][:count]
    failed = {one.case.case_id: one for one in chosen}
    cases = {next(iter(w.case.initial_state["invoices"])): w.case for w in chosen}  # type: ignore

    def ask(asked: Asked) -> list[Receipt]:
        engine = Planted(set() if asked.model == "stronger" else lacks, cases, lucky)
        with tempfile.TemporaryDirectory() as place:
            said = asked.answer(workflow, engine, Path(place), lambda: None)
        return [Receipt.model_validate_json(line) for line in said["receipts"]]

    retries = Retries(
        work="invoices",
        workflow=workflow,
        model="small",
        failed=failed,
        examples=_worked(32, 60),
        repair=ADVICE,
        stronger="stronger",
        ask=ask,
    )
    return find_causes(list(failed), retries.available(), retries, CausePolicy(failures=count))


def _share(findings: Sequence[Finding], fits: Callable[[Finding], bool]) -> float:
    return sum(map(fits, findings)) / len(findings)


@pytest.mark.parametrize("lack", [S.LOOK_UP, S.ARITHMETIC, S.SKILL, S.INSTRUCTION])
def test_what_a_model_lacks_is_found(lack: Suspect) -> None:
    findings = _traced({lack}, {"approval", "pay", "mismatch"})
    # The stronger model has it too. That is another cause, and both are kept.
    assert _share(findings, lambda f: set(f.suspects) == {lack, S.MODEL_SIZE}) >= 0.75
    assert summarize(findings).suspects[lack] >= 10
    others = set(Suspect) - {lack, S.MODEL_SIZE}
    assert not any(others & set(f.suspects) for f in findings if f.evidence)


def test_only_a_stronger_model_manages() -> None:
    findings = _traced({S.MODEL_SIZE}, {"approval", "pay"})
    assert _share(findings, lambda f: f.suspects == (S.MODEL_SIZE,)) >= 0.75


def test_a_tool_that_does_not_answer_is_the_cause_only_where_it_happened() -> None:
    findings = _traced({S.NO_ANSWER}, {"pay_timeout"}, faults=True, count=8)
    assert _share(findings, lambda f: S.NO_ANSWER in f.suspects) >= 0.75


def test_wrong_tool_replies_are_not_blamed_on_the_model() -> None:
    findings = _traced(
        set(), {"pay"}, simulator=WrongReplies(), checked=invoices.InvoiceSimulator()
    )
    assert _share(findings, lambda f: f.suspects == (S.TOOL,)) >= 0.75
    failures = [Failure(case_id=f.case_id, solvable=True, repaired=False) for f in findings]
    policy = DiagnosisPolicy(minimum_failures=5, maximum_outside_share=0.3, enough_repaired=0.9)
    assert diagnose(failures, policy).next_step is NextStep.TRAIN
    assert diagnose(failures, policy, findings).next_step is NextStep.FIX_OUTSIDE


def test_a_wrong_grader_is_found_by_a_second_marker() -> None:
    findings = _traced(
        set(), {"approval", "pay"}, grader=WrongGrader(), second_marker=invoices.InvoiceGrader()
    )
    assert _share(findings, lambda f: f.suspects == (S.GRADER,)) >= 0.75


def test_two_things_that_are_missing_at_once() -> None:
    both = {S.LOOK_UP, S.ARITHMETIC}
    findings = _traced(both, {"approval", "pay"})
    assert _share(findings, lambda f: set(f.together) == both) >= 0.6
    assert all(set(f.suspects) <= {S.MODEL_SIZE} for f in findings)


def test_nothing_is_blamed_when_nothing_helps() -> None:
    """With tries that are right by luck, over many cases."""
    for lucky in (0.06, 0.3):
        workflow_lacks = {S.LOOK_UP, S.ARITHMETIC, S.SKILL, S.INSTRUCTION}
        findings = _without_help(workflow_lacks, lucky)
        steady = [f for f in findings if not f.unsteady]
        assert len(steady) > 100
        assert sum(bool(f.suspects or f.together) for f in steady) <= 0.05 * len(steady)


def _without_help(lacks: set[Suspect], lucky: float) -> list[Finding]:
    rng = random.Random(4)

    def retry(names: Sequence[str], changed: Any, tries: int) -> dict[str, list[bool]]:
        return {name: [rng.random() < lucky for _ in range(tries)] for name in names}

    names = [f"c{number}" for number in range(300)]
    return find_causes(names, sorted(lacks), retry, CausePolicy(failures=300))


def test_a_failure_that_does_not_repeat_needs_no_cause() -> None:
    asked: list[Any] = []

    def retry(names: Sequence[str], changed: Any, tries: int) -> dict[str, list[bool]]:
        asked.append((tuple(names), changed))
        return {n: [n == "sometimes" or bool(changed)] * tries for n in names}

    one, other = find_causes(["sometimes", "never"], [S.SKILL], retry)
    assert one.unsteady and one.explained and not one.suspects
    assert other.suspects == (S.SKILL,) and other.evidence[0].chance < 0.001
    # Nothing was spent on the one that works by itself.
    assert asked == [(("sometimes", "never"), ()), (("never",), (S.SKILL,))]
    told = summarize([one, other])
    assert (told.failures, told.unsteady, told.unexplained) == (2, 1, 0)
    assert told.rates[S.SKILL] == (1.0, 0.0)


def test_fishers_test() -> None:
    assert more_often(8, 8, 0, 8) == pytest.approx(1 / 12870)
    assert more_often(4, 8, 4, 8) > 0.5
    assert more_often(0, 8, 0, 8) == 1


def test_a_failure_counts_under_each_of_its_causes() -> None:
    policy = DiagnosisPolicy(minimum_failures=1, maximum_outside_share=0.3, enough_repaired=0.9)
    found = diagnose(
        [
            Failure(case_id="a", found=frozenset({Cause.TOOL_FAILURE, Cause.POOR_LABEL})),
            Failure(case_id="b", solvable=True),
            Failure(case_id="c"),
        ],
        policy,
    )
    assert found.causes == Counter(
        {Cause.TOOL_FAILURE: 1, Cause.POOR_LABEL: 1, Cause.MODEL_BEHAVIOUR: 1}
    )
    assert found.unexplained == 1 and found.trainable == ("b",)


def test_what_is_shown_is_neither_the_answer_nor_the_same_request() -> None:
    workflow = WORKFLOWS["invoices"]
    for one in _worked(33, 9):
        records = records_of(workflow, one)
        assert records and "pay_invoice" not in records and "close_invoice" not in records
        shown = example_for(workflow, one, (*_worked(33, 9), *_worked(32, 60)))
        assert shown and next(iter(one.case.initial_state["invoices"])) not in shown  # type: ignore
