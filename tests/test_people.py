from pathlib import Path
from typing import Any

import pytest

from autonode_core.environments import Receipt, run_attempt
from autonode_core.errors import ContractError
from autonode_core.evaluation.people import (
    BlindSet,
    Item,
    JudgeErrors,
    Judgement,
    Label,
    ReviewPolicy,
    agreement,
    blind,
    for_people,
    measure_judge,
    read_sheet,
    review,
    write_sheet,
)
from autonode_testbench.helpdesk import (
    FinalStateGrader,
    HelpdeskSimulator,
    careful_agent,
    generate_cases,
    hasty_agent,
    task_spec,
)

SECRET = b"0123456789abcdef"
RULES = ReviewPolicy(
    minimum_agreement=0.7, maximum_wrong_passes=0.05, maximum_wrong_fails=0.1, minimum_labels=10
)


def work(agent: Any, count: int = 60) -> list[Receipt]:
    cases = generate_cases(4, count)
    return [run_attempt(task_spec(), HelpdeskSimulator(), c, agent).receipt for c in cases]


def show(receipt: Receipt) -> str:
    return receipt.model_dump_json(exclude={"case_id"})


@pytest.fixture(scope="module")
def made() -> dict[str, list[Receipt]]:
    return {"model-old": work(hasty_agent), "model-new": work(careful_agent)}


@pytest.fixture(scope="module")
def blinded(made: dict[str, list[Receipt]]) -> BlindSet:
    return blind(made, show, lambda r: "helpdesk", SECRET)


def test_reviewers_cannot_tell_whose_work_it_is(
    made: dict[str, list[Receipt]], blinded: BlindSet
) -> None:
    assert len(blinded.items) == len(blinded.key) == 120
    text = "".join(item.model_dump_json() for item in blinded.items)
    assert "model-" not in text and not any(r.case_id in text for r in made["model-new"])
    first = [blinded.key[item.item][0] for item in blinded.items[:60]]
    assert 15 < first.count("model-old") < 45
    other = blind(made, show, lambda r: "helpdesk", b"another secret 1")
    assert not other.key.keys() & blinded.key.keys()


def test_work_that_gives_the_model_away_is_refused(made: dict[str, list[Receipt]]) -> None:
    with pytest.raises(ContractError, match="not_blind"):
        blind(made, lambda r: "done by model-new", lambda r: "x", SECRET)
    with pytest.raises(ContractError, match="weak_secret"):
        blind(made, show, lambda r: "x", b"short")
    with pytest.raises(ContractError, match="repeated_case"):
        blind({"a-model": made["model-new"] * 2}, lambda r: "", lambda r: "x", SECRET)


def test_blind_labels_lead_back_to_each_model(
    made: dict[str, list[Receipt]], blinded: BlindSet, tmp_path: Path
) -> None:
    """From spreadsheets to a score per model, with reviewers who read the final state."""
    truth = {
        (name, r.case_id): FinalStateGrader().grade(r).success
        for name, receipts in made.items()
        for r in receipts
    }
    labels = []
    orders = []
    for reviewer in ("sara", "omar"):
        path = tmp_path / f"{reviewer}.csv"
        write_sheet(path, blinded.items, reviewer)
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        orders.append([line.split(",")[0] for line in lines[1:]])
        filled = [lines[0]]
        for line in lines[1:]:
            good = truth[blinded.key[line.split(",")[0]]]
            assert line.endswith(",,")
            filled.append(line[:-2] + (",Yes ," if good else ",no,wrong record"))
        path.write_text("\n".join(filled), encoding="utf-8")
        labels += read_sheet(path, reviewer)
    assert orders[0] != orders[1] and set(orders[0]) == set(orders[1])
    found = review(blinded.items, labels, RULES)
    assert found.agreement == {"helpdesk": 1} and not found.disputed and not found.unfinished
    assert {blinded.key[item]: good for item, good in found.settled.items()} == truth
    assert any(label.note == "wrong record" for label in labels)


def test_the_sheet_is_safe_to_open_and_strict_to_read(tmp_path: Path) -> None:
    path = tmp_path / "s.csv"
    items = [Item(item="a", category="x", work='=HYPERLINK("http://x")')]
    write_sheet(path, items, "sara")
    assert ",\"'=HYPERLINK" in path.read_text(encoding="utf-8-sig")
    assert read_sheet(path, "sara") == []
    path.write_text(path.read_text(encoding="utf-8").rstrip().removesuffix(",,") + ",maybe,")
    with pytest.raises(ContractError, match="'maybe', not yes or no"):
        read_sheet(path, "sara")
    path.write_text("item,work\na,b\n")
    with pytest.raises(ContractError, match="no column"):
        read_sheet(path, "sara")


def label(item: str, reviewer: str, success: bool) -> Label:
    return Label(item=item, reviewer=reviewer, success=success)


def test_someone_else_settles_a_dispute() -> None:
    items = [Item(item=name, category="x", work="") for name in "abc"]
    labels = [label("a", "sara", True), label("a", "omar", True), label("b", "sara", True)]
    labels += [label("b", "omar", False), label("c", "sara", True)]
    found = review(items, labels, RULES)
    assert (found.settled, found.disputed, found.unfinished) == ({"a": True}, ("b",), ("c",))
    settled = review(items, labels, RULES, [label("b", "lina", False)])
    assert settled.settled == {"a": True, "b": False} and not settled.disputed
    # A settled dispute was still a disagreement.
    assert settled.agreement == found.agreement

    # One person's decision does not stand in for the missing reviewers.
    assert review(items, labels, RULES, [label("c", "lina", True)]).unfinished == ("c",)
    for more, decisions, code in (
        ([], [label("b", "omar", True)], "not_independent"),
        ([], [label("b", "lina", True)] * 2, "repeated_label"),
        ([], [label("z", "lina", True)], "unknown_item"),
        ([label("a", "sara", False)], [], "repeated_label"),
        ([label("z", "sara", False)], [], "unknown_item"),
    ):
        with pytest.raises(ContractError, match=code):
            review(items, labels + more, RULES, decisions)


def test_agreement_is_measured_against_chance() -> None:
    yes, no, split = [True, True], [False, False], [True, False]
    assert agreement([yes, no] * 5) == 1
    # Krippendorff's alpha worked out by hand: 1 - 19 * 2 / (2 * 15 * 5).
    assert agreement([yes] * 7 + [no] * 2 + [split]) == pytest.approx(1 - 19 * 2 / 150)
    assert agreement([split] * 10) == pytest.approx(1 - 19 * 20 / 200)
    # One answer says nothing about agreement, and neither do people who always say yes.
    assert agreement([yes, no, [True]]) == agreement([yes, no])
    # Three reviewers, one of them of another opinion.
    assert agreement([yes, no, [True, True, False]]) == pytest.approx(1 - 6 * 2 / 24)
    assert agreement([yes] * 10) is None and agreement([]) is None


def test_the_judge_is_measured_per_category_on_labels_it_never_saw() -> None:
    items = [Item(item=f"{c}{n}", category=c, work="") for c in "xy" for n in range(40)]
    settled = {item.item: int(item.item[1:]) % 2 == 0 for item in items}
    judged = {name: Judgement(success=good) for name, good in settled.items()}
    for name in ("y1", "y3"):
        judged[name] = Judgement(success=True)
    judged["x0"] = Judgement(success=False)
    errors = measure_judge(items, settled, judged)
    assert errors == {"x": JudgeErrors(20, 20, 1, 0), "y": JudgeErrors(20, 20, 0, 2)}
    assert errors["x"].within(RULES) and not errors["y"].within(RULES)
    assert not JudgeErrors(20, 9, 0, 0).within(RULES)
    assert not JudgeErrors(20, 20, 3, 0).within(RULES)
    with pytest.raises(ContractError, match="tuned on x3"):
        measure_judge(items, settled, judged, tuned_on={"x3"})
    with pytest.raises(ContractError, match="unmatched_cases"):
        measure_judge(items, settled, {})


def test_what_must_still_go_to_people() -> None:
    policy = RULES.model_copy(update={"high_impact": ("pay",)})
    good, poor = JudgeErrors(20, 20, 0, 0), JudgeErrors(20, 20, 0, 5)
    items = [Item(item=c, category=c, work="") for c in ("pay", "vague", "poor", "new", "ok")]
    items += [Item(item=name, category="ok", work="") for name in ("unsure", "silent")]
    judged = {i.item: Judgement(success=True, sure=i.item != "unsure") for i in items}
    del judged["silent"]
    agreements = {"pay": 1.0, "vague": 0.4, "poor": 0.9, "new": 0.9, "ok": 0.7}
    errors = {"pay": good, "vague": good, "poor": poor, "ok": good}
    found = for_people(items, judged, errors, agreements, policy)
    assert "ok" not in found and len(found) == 6
    assert found["pay"] == "high impact"
    assert "agree" in found["vague"]
    assert found["poor"] == found["new"] == "the judge is not proven on this kind of work"
    assert found["unsure"] == found["silent"] == "the judge is not sure"
    # Never measured, or everyone always agreed on one answer: not enough to trust a judge.
    assert "ok" in for_people(items, judged, errors, {"ok": None}, policy)
