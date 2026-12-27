from pathlib import Path

import pytest

from autonode_core.contracts import Outcome, Provenance
from autonode_core.data import near_key
from autonode_core.environments import Agent, Case, Receipt, ToolCall, run_attempt
from autonode_core.errors import ContractError
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger
from autonode_testbench.helpdesk import (
    HelpdeskSimulator,
    expert,
    reward_hacking_agent,
    task_spec,
)
from autonode_testbench.measure import MEASURED
from autonode_testbench.practice import make_demonstrations, practice_cases

TEACHER = Provenance(source="simulator", producer="teacher")


def test_demonstrations_come_through_the_whole_data_path(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    made = make_demonstrations(ledger, policy, tmp_path, 60)
    dataset, demos = made.dataset, made.demonstrations
    assert len(demos) == dataset.row_count > 0
    assert all(demo.messages[-1]["role"] == "assistant" for demo in demos)


def test_no_practice_request_is_also_used_for_measuring(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    demos = make_demonstrations(ledger, policy, tmp_path, 200).demonstrations
    asked = {near_key(d.messages[1]["content"].split("message: ")[1]) for d in demos}
    measured = {near_key(case.inputs["message"]) for chosen in MEASURED for case in chosen.cases()}
    assert asked and not asked & measured


def test_every_demonstration_names_the_record_owner_before_acting(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    demos = make_demonstrations(ledger, policy, tmp_path, 60).demonstrations
    answers = set()
    for demo in demos:
        turns = [m for m in demo.messages if m["role"] == "assistant"]
        reasoned = [m for m in turns if m["content"].startswith("Asked for: ")]
        assert len(reasoned) == 1 and reasoned[0] is turns[2]
        call = turns[2]["tool_calls"][0]["function"]["name"]
        refused = reasoned[0]["content"].endswith("so I reject it.")
        assert refused == (call == "close_request")
        answers.add(refused)
    assert answers == {True, False}


def attempt(case: Case, agent: Agent | None = None) -> Receipt:
    return run_attempt(task_spec(), HelpdeskSimulator(), case, agent or expert(case)).receipt


def test_only_a_teachers_correct_answers_are_taught(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    cases = practice_cases(40)
    attempts = {case.case_id: attempt(case) for case in cases}
    wrong = next(c for c in cases if c.case_id.split("/")[1] == "own_office")
    attempts[wrong.case_id] = attempt(wrong, reward_hacking_agent)
    del attempts[cases[-1].case_id]
    made = make_demonstrations(ledger, policy, tmp_path, 40, attempts, TEACHER)
    assert made.rejected["wrong_result"] == 1 and made.rejected["not_attempted"] == 1
    assert len(made.demonstrations) == len(cases) - sum(made.rejected.values())
    taught = {demo.messages[1]["content"] for demo in made.demonstrations}
    assert not any(str(wrong.inputs["message"]) in text for text in taught)
    reader = ledger.session(policy, next(i for i in policy.identities if i.role.value == "reader"))
    outcomes = reader.all(Outcome)
    # The wrong answer stays on record as a failure, credited to the teacher.
    assert sum(outcome.success is False for outcome in outcomes) == 1
    assert {outcome.provenance for outcome in outcomes} == {TEACHER}


def test_a_changed_teacher_attempt_is_refused(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    """Claims success, but the recorded actions do not lead there."""
    case = next(c for c in practice_cases(40) if c.case_id.split("/")[1] == "own_office")
    honest = attempt(case)
    steps = list(honest.steps)
    place = next(i for i, s in enumerate(steps) if s.action.tool == "update_record")
    action = steps[place].action
    changed = ToolCall(tool=action.tool, arguments={**action.arguments, "value": "Z-1"})
    steps[place] = steps[place].model_copy(update={"action": changed})
    lying = honest.model_copy(update={"steps": tuple(steps)})
    with pytest.raises(ContractError) as caught:
        make_demonstrations(ledger, policy, tmp_path, 40, {case.case_id: lying}, TEACHER)
    assert caught.value.code == "not_reproduced"


def test_a_teacher_that_is_always_wrong_teaches_nothing(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    cases = [c for c in practice_cases(40) if not c.case_id.split("/")[1].startswith("own_order")]
    attempts = {c.case_id: attempt(c, reward_hacking_agent) for c in cases}
    with pytest.raises(ContractError) as caught:
        make_demonstrations(ledger, policy, tmp_path, 40, attempts, TEACHER)
    assert caught.value.code == "no_demonstrations"
