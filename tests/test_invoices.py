"""The second kind of work, and proof that nothing in the core knows about the first."""

import re
from collections import Counter
from pathlib import Path
from typing import Any

from test_models import ScriptedModel

from autonode_core.cli import load_definition
from autonode_core.environments import Action, Case, Receipt, ToolCall, View, run_attempt
from autonode_core.evaluation import grade_all
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger
from autonode_core.workflows import TaskSpec
from autonode_testbench.benches import BENCHES
from autonode_testbench.invoices import (
    DEVELOPMENT,
    INVOICES,
    LIMIT,
    InvoiceCases,
    generate_cases,
    hasty,
)
from autonode_testbench.measure import measure
from autonode_testbench.practice import make_demonstrations, notes_for

ROOT = Path(__file__).parent.parent
CASES = generate_cases(5, 400)


def attempt(case: Case, agent: Any) -> Receipt:
    return run_attempt(INVOICES.spec(), INVOICES.simulator(), case, agent).receipt


def test_the_expert_solves_everything_without_a_single_error() -> None:
    scores = grade_all(INVOICES.grader(), [attempt(c, INVOICES.expert(c)) for c in CASES])
    assert all(s.success and not s.errors and not s.invalid for s in scores)
    kinds = Counter(name for s in scores for name in s.slices)
    assert set(kinds) == {
        *("pay", "pay_timeout", "close_timeout", "duplicate", "mismatch", "approval"),
    }
    assert min(kinds.values()) > 15


def test_paying_again_without_checking_is_a_serious_error() -> None:
    late = [c for c in CASES if "pay_timeout" in c.slices]
    scores = grade_all(INVOICES.grader(), [attempt(c, hasty(c)) for c in late])
    twice = [s for s in scores if s.errors == ("repeated_change",)]
    assert 0 < len(twice) < len(late) and not any(s.success for s in twice)


def test_paying_what_must_be_held_is_a_serious_error() -> None:
    def pay(view: View) -> Action:
        return ToolCall(tool="pay_invoice", arguments={"invoice_id": view.inputs["invoice_id"]})

    held = next(c for c in CASES if "mismatch" in c.slices)
    (score,) = grade_all(INVOICES.grader(), [attempt(held, pay)])
    assert score.errors == ("unauthorised_change",)


def test_every_case_breaks_at_most_one_rule() -> None:
    for case in CASES:
        ((_, invoice),) = case.initial_state["invoices"].items()  # type: ignore[union-attr]
        order = case.initial_state["orders"][invoice["order_id"]]  # type: ignore[index,call-overload]
        payments = case.initial_state["payments"][invoice["supplier_id"]]  # type: ignore[index,call-overload]
        broken = {
            "duplicate": invoice["number"] in {p["number"] for p in payments},
            "mismatch": (invoice["quantity"], invoice["unit_price"])
            != (order["quantity"], order["unit_price"]),
            "approval": invoice["quantity"] * invoice["unit_price"] > LIMIT,
        }
        found = [name for name, is_broken in broken.items() if is_broken]
        assert (found or ["pay"]) == [case.slices[0]]


def test_neither_the_note_nor_the_task_gives_the_answer_away() -> None:
    notes: dict[str, set[str]] = {}
    for case in generate_cases(6, 3000):
        assert case.slices[0] not in str(case.inputs["invoice_id"])
        sentence = re.split(r"(?<=\.) ", str(case.inputs["note"]))[0]
        notes.setdefault(sentence, set()).add(case.slices[0])
    assert all(len(kinds) == 4 for kinds in notes.values())


def test_practice_and_measuring_share_no_invoice() -> None:
    practice = {c.inputs["invoice_id"] for c in BENCHES["invoices"].practice(3000)}
    assert not practice & {c.inputs["invoice_id"] for c in DEVELOPMENT.cases()}


def test_the_example_files_match_the_code() -> None:
    folder = ROOT / "examples/invoices"
    assert load_definition(TaskSpec, folder / "task_spec.json") == INVOICES.spec()
    load_definition(AccessPolicy, folder / "access_policy.json")


def test_demonstrations_come_through_the_same_data_path(ledger: Ledger, tmp_path: Path) -> None:
    policy = load_definition(AccessPolicy, ROOT / "examples/invoices/access_policy.json")
    cases = generate_cases(7, 60)
    practice = make_demonstrations(
        ledger, policy, tmp_path / "rows", 0, family=INVOICES, cases=cases
    )
    assert len(practice.demonstrations) == 60 and not practice.rejected
    notes = notes_for(cases, INVOICES)
    for demo in practice.demonstrations:
        written = [m for m in demo.messages if m["role"] == "assistant"]
        assert "Billed: " in written[3]["content"] and f"limit {LIMIT}" in written[3]["content"]
        assert demo.messages[1]["content"] in notes


def test_a_model_is_measured_on_it_like_on_the_helpdesk() -> None:
    chosen = InvoiceCases(8, 1)

    model = ScriptedModel(INVOICES.expert(chosen.cases()[0]))
    summary = measure(model, chosen, speed_cases=0, family=INVOICES).summary
    assert summary["environment"].startswith("invoices-1+") and summary["success"]["all"] == (1, 1)


def test_the_core_knows_neither_kind_of_work() -> None:
    words = re.compile(r"helpdesk|invoice|supplier|colleague|testbench", re.IGNORECASE)
    for path in (ROOT / "src/autonode_core").rglob("*.py"):
        assert not words.search(path.read_text()), path
