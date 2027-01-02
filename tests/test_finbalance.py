"""FinBalance as a workflow: clean cases, two judges, and the whole comparison with scripted
models. The records here are made up, in the benchmark's own form."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from laptop import BASE, Laptop

from autonode_core import live
from autonode_core.contracts import Method
from autonode_core.environments import Case, Finish, ToolCall, run_attempt
from autonode_core.evaluation import grade
from autonode_core.loop import CaseSets
from autonode_core.selection import TrialPolicy
from autonode_testbench import finbalance_cases
from autonode_testbench.finbalance import WORKFLOW, balance_sheet, expert, pay
from autonode_testbench.finbalance_cases import to_case
from autonode_testbench.finbalance_run import compare, prepare

TYPES = {
    "Cash": "asset",
    "Accounts Receivable": "asset",
    "Accumulated Depreciation": "contra_asset",
    "Accounts Payable": "liability",
    "Owner's Equity": "equity",
    "Retained Earnings": "equity",
    "Service Revenue": "revenue",
    "Depreciation Expense": "expense",
}


def record(number: int, code: str | None = None, industry: str = "retail") -> dict[str, Any]:
    name = f"COV_NEG_{number:02d}_{code.upper()}" if code else f"COV_RET_M1_{number:04d}"
    sold = 100.5 + number
    entries = [
        (["D003", "D002"], "Accounts Receivable", "Service Revenue", sold),
        (["D004"], "Depreciation Expense", "Accumulated Depreciation", 20.25),
    ]
    return {
        "record_id": name,
        "industry": industry,
        "difficulty_level": 2,
        "period_start": "2024-12-01",
        "period_end": "2024-12-31",
        "opening_balance": {
            "assets": {"Cash": 500.0, "Accumulated Depreciation": 40.0},
            "liabilities": {"Accounts Payable": 60.0},
            "equity": {"Owner's Equity": 400.0},
        },
        "allowed_accounts": list(TYPES),
        "documents": [
            {
                "doc_id": "D002",
                "doc_type": "customer_invoice",
                "title": "Customer Invoice",
                "ocr_text": f"Total {sold}\nAccount 1002-{name[-4:]}",
            }
        ],
        "expected_entries": []
        if code
        else [
            {"doc_refs": refs, "debit_account": debit, "credit_account": credit, "amount": amount}
            for refs, debit, credit, amount in entries
        ],
        "expected_balance_sheet": {
            "assets": {
                "Cash": 500.0,
                "Accounts Receivable": sold,
                "Accumulated Depreciation": -60.25,
            },
            "liabilities": {"Accounts Payable": 60.0},
            "equity": {"Owner's Equity": 400.0, "Retained Earnings": round(sold - 20.25, 2)},
        },
        "expected_inconsistency_codes": [code] if code else [],
        "metadata": {
            "entity_name": f"Company {number}",
            "period_label": "December 2024",
            "currency_code": "USD",
            "currency_symbol": "$",
            "functional_currency_code": "USD",
            "date_format": "YYYY-MM-DD",
            "tax_regime": "none",
        },
    }


def case(number: int = 1, code: str | None = None, split: str = "exam", **about: Any) -> Case:
    return to_case(record(number, code, **about), TYPES, split)


def done(case: Case, *actions: Any) -> tuple[Any, Any]:
    """What both judges say about these actions."""
    waiting = iter((*actions, Finish(message="done")))
    receipt = run_attempt(WORKFLOW.spec, WORKFLOW.simulator, case, lambda view: next(waiting))
    return grade(WORKFLOW.grader, receipt.receipt), grade(WORKFLOW.reward, receipt.receipt)


def file(entries: Any) -> ToolCall:
    return ToolCall(tool="file_entries", arguments={"entries": entries})


def test_a_packet_does_not_say_what_is_wrong_with_it() -> None:
    bad, good = case(7, "tax_total_mismatch"), case(7)
    for one in (bad, good):
        said = one.case_id + str(one.inputs)
        assert "NEG" not in said and "0007" not in said and "level" not in said.lower()
        assert "MISMATCH" not in said and "mismatch" not in said
    form = [finbalance_cases.re.sub(r"\d", "9", str(c.inputs)) for c in (bad, good)]
    assert form[0] == form[1]


def test_what_gives_contradictions_away_is_found() -> None:
    bad = [case(n, "tax_total_mismatch") for n in range(10, 20)]
    good = [case(n) for n in range(20, 30)]
    assert finbalance_cases.giveaways([*bad, *good]) == []
    marked = [
        one.model_copy(update={"inputs": {"packet": f"{one.inputs['packet']} NEG"}}) for one in bad
    ]
    [found] = finbalance_cases.giveaways([*marked, *good])
    assert found.startswith("NEG: 100%")


def test_a_record_whose_balance_comes_out_differently_is_refused() -> None:
    wrong = record(1)
    wrong["expected_balance_sheet"]["assets"]["Cash"] = 501.0
    with pytest.raises(ValueError, match="Cash comes out differently"):
        to_case(wrong, TYPES, "exam")


def test_the_right_entries_are_right_for_both_judges_in_any_order() -> None:
    right: Any = case().expected_state["entries"]
    turned = [{**one, "doc_refs": one["doc_refs"][::-1]} for one in reversed(right)]
    for entries in (right, turned):
        for score in done(case(), file(entries)):
            assert score.success and score.points == 1 and pay(score) == 1


@pytest.mark.parametrize(
    ("change", "test_points", "practice_points"),
    [
        (lambda e: [{**e[0], "doc_refs": ["D002"]}, e[1]], 0.5, 0.8),
        (lambda e: [{**e[0], "amount": 1.0}, e[1]], 0.5, 0.5),
        (lambda e: [e[0]], 0.5, 0.5),
        # The same one twice is one too many.
        (lambda e: [*e, e[0]], 2 / 3, 2 / 3),
        (lambda e: [*e, *[{**e[0], "amount": 5.0 + n} for n in range(6)]], 0.25, 0.25),
    ],
)
def test_points_for_entries(change: Any, test_points: float, practice_points: float) -> None:
    exam, practice = done(case(), file(change(case().expected_state["entries"])))
    assert not exam.success and not practice.success
    assert exam.points == pytest.approx(test_points)
    assert practice.points == pytest.approx(practice_points)
    assert pay(practice) == pytest.approx(0.75 * practice_points)


def test_contradictions_are_reported_instead_of_entries() -> None:
    bad = case(3, "tax_total_mismatch")

    def report(*codes: str) -> ToolCall:
        return ToolCall(tool="report_contradiction", arguments={"codes": list(codes)})

    exam, practice = done(bad, report("tax_total_mismatch"))
    assert exam.success and practice.success
    exam, practice = done(bad, report("tax_rate_mismatch"))
    assert (exam.points, practice.points) == (0, 0.3) and not practice.success
    for wrong in (done(case(), report("tax_rate_mismatch")), done(bad, file(_some())), done(bad)):
        assert [score.points for score in wrong] == [0, 0]
        assert not any(score.success for score in wrong)


def _some() -> Any:
    return case().expected_state["entries"]


def test_a_closed_period_stays_as_it_was_filed() -> None:
    wrong = [{**_some()[0], "amount": 3.0}]
    for score in done(case(), file(wrong), file(_some())):
        assert not score.success and score.points == 0


@pytest.mark.parametrize(
    "entry",
    [
        {"amount": "100.5"},
        {"amount": 10**400},
        {"amount": True},
        {"amount": -1},
        {"debit_account": "Petty Cash"},
        {"debit_account": ["Cash"]},
        {"doc_refs": "D002"},
        {"more": 1},
    ],
)
def test_what_cannot_be_read_is_refused_and_can_be_done_again(entry: Any) -> None:
    broken = [{**_some()[0], **entry}]
    for score in done(case(), file(broken), file(_some())):
        assert score.success


def test_the_ledger_adds_up() -> None:
    sheet = balance_sheet(case().expected_state)
    assert sheet["assets"]["Accumulated Depreciation"] == -60.25
    assert sum(sheet["assets"].values()) == pytest.approx(
        sum(sheet["liabilities"].values()) + sum(sheet["equity"].values())
    )


@pytest.fixture
def few(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Case]:
    """A small benchmark on disk, by packet."""
    codes = [None, None, "tax_total_mismatch"]
    made = {
        split: [case(at + n, codes[n % 3], split) for n in range(count)]
        for split, at, count in (("practice", 100, 30), ("choice", 200, 30), ("exam", 300, 30))
    }
    new = [case(400 + n, None, "exam", industry="property_management") for n in range(30)]
    exams = tmp_path / "cases" / "exams"
    exams.mkdir(parents=True)
    for name, sets in (
        ("validation", {"choice": made["choice"]}),
        ("published", {"known_industries": made["exam"], "new_industries": new}),
    ):
        found = CaseSets(written_by="nobody", sets=sets, unfamiliar=tuple(sets))
        (exams / f"{name}.json").write_text(found.model_dump_json())
    lines = [one.model_dump_json() + "\n" for one in made["practice"]]
    (tmp_path / "cases" / "practice.jsonl").write_text("".join(lines))
    monkeypatch.setattr(finbalance_cases, "HOME", tmp_path / "cases")
    return {str(c.inputs["packet"]): c for cases in (*made.values(), new) for c in cases}


def test_the_whole_comparison_ends_without_a_release(tmp_path: Path, few: dict[str, Case]) -> None:
    def right(view: Any) -> Any:
        return expert(few[view.inputs["packet"]])(view)

    def sometimes(view: Any) -> Any:
        said = few[view.inputs["packet"]]
        return right(view) if "contradiction" not in said.slices else Finish(message="No idea.")

    gpu = Laptop(tmp_path / "gpu")
    gpu.teacher = gpu.teacher_model = None
    gpu.agents["untrained"] = lambda view: Finish(message="I don't know.")
    gpu.results_in[Method.SFT], gpu.results_in[Method.REINFORCEMENT] = sometimes, right
    trials = TrialPolicy(efforts=(1,), compute_per_trial=100, total_compute=200)
    desk = prepare(tmp_path / "desk", gpu, BASE, {"vllm": "x"}, trials=trials, practice=30)  # type: ignore[arg-type]
    desk.acceptance = desk.acceptance.model_copy(update={"minimum_cases": 20})
    first: list[str] = []
    gpu.before_waiting = first.append
    ended, told = compare(desk)

    # What the untrained model answers is there before anything is trained.
    kinds = [key.split("/")[0] for key in first]
    assert kinds[:2] == ["measure", "measure"] and kinds.index("train") >= 2
    # Each model answers the exam once, and lessons are only given once.
    assert set(gpu.jobs.values()) == {1}
    assert [method for method, *_ in gpu.taught] == [Method.SFT, Method.REINFORCEMENT]
    # Nobody may release it, whatever it can do.
    assert ended.ending == "pause" and "automation_not_allowed" in ended.reason
    assert desk.in_use() == desk.original

    right_ones = {name: scores["all"]["right"] for name, scores in told["scores"].items()}
    assert right_ones == {"untrained": 0, "supervised": 50, "supervised_then_practice": 60}
    assert told["scores"]["supervised"]["contradiction"]["nothing_filed"] == 10
    rows = [json.loads(line) for line in (desk.folder / "answers.jsonl").open()]
    assert len(rows) == 60 and all(len(row["answers"]) == 3 for row in rows)
    assert json.loads((desk.folder / "results.json").read_text())["cost"] is not None
    # A second time nothing is done again.
    compare(desk)
    assert set(gpu.jobs.values()) == {1}
    # Everything that the page showed can be played back.
    kept = [told for _, told in live.versions(desk.folder / "live-history")]
    assert len(kept) > 1 and kept[-1]["ended"] is not None


def test_the_reward_is_said_in_words() -> None:
    from autonode_core.training.reinforce import _in_words

    assert _in_words(pay).startswith("Points for every right entry")
    assert WORKFLOW.pay is pay and replace(WORKFLOW, pay=None).pay is None


@pytest.mark.parametrize("amount", ["1e400", "Infinity", "NaN"])
def test_a_number_without_an_end_is_an_invalid_call_and_ends_no_job(amount: str) -> None:
    from autonode_core.models import Decoding, Generation, ModelAgent

    class Endless:
        def generate(self, *_: Any) -> Generation:
            entry = json.dumps(_some()[0]).replace("101.5", amount)
            calls = (("file_entries", f'{{"entries": [{entry}]}}'),)
            return Generation("", calls, "tool_calls", 1, 1, 1.0)

    done = run_attempt(
        WORKFLOW.spec,
        WORKFLOW.simulator,
        case(),
        ModelAgent(Endless(), Decoding()),
        WORKFLOW.limits,
    )
    assert done.error is None and {s.result.status for s in done.receipt.steps} == {"invalid"}
