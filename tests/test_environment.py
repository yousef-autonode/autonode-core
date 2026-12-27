import copy
import re
from typing import Any

import pytest

from autonode_core.contracts.base import digest_of
from autonode_core.environments import (
    Action,
    AttemptStatus,
    Case,
    Fault,
    Finish,
    Limits,
    RecordedReplay,
    ToolCall,
    ToolStatus,
    View,
    require_interactive,
    run_attempt,
    run_group,
    verify_simulator,
)
from autonode_core.errors import ContractError, PolicyViolation
from autonode_testbench.helpdesk import (
    FinalStateGrader,
    HelpdeskSimulator,
    careful_agent,
    expert,
    generate_cases,
    hasty_agent,
    task_spec,
)
from autonode_testbench.wording import KNOWN, PRACTICE, STANDARD, Wording, independent

SPEC, SIM = task_spec(), HelpdeskSimulator()


def order_case(fault: Fault) -> Case:
    return next(c for c in generate_cases(1, 200) if c.faults.get("order_item") is fault)


def script(*actions: Action) -> Any:
    return lambda view: actions[len(view.history)] if len(view.history) < len(actions) else Finish()


def test_two_resets_start_identically_and_leave_the_case_alone() -> None:
    for case in generate_cases(1, 20):
        before = copy.deepcopy(case)
        results = run_group(SPEC, SIM, case, careful_agent, 3)
        assert {r.receipt.initial_digest for r in results} == {digest_of(case.initial_state)}
        assert len({r.receipt.digest() for r in results}) == 1
        assert case == before


def test_cases_are_reproducible_and_seeds_do_not_overlap() -> None:
    assert generate_cases(3, 50) == generate_cases(3, 50)
    one, two = generate_cases(3, 200), generate_cases(4, 200)
    assert not {c.family for c in one} & {c.family for c in two}


def test_an_alternate_action_has_its_own_outcome() -> None:
    case = order_case(Fault.TIMEOUT_AFTER_EFFECT)
    careful = run_attempt(SPEC, SIM, case, careful_agent).receipt
    hasty = run_attempt(SPEC, SIM, case, hasty_agent).receipt
    person = case.family
    orders = [r.final_state["people"][person]["orders"] for r in (careful, hasty)]  # type: ignore
    assert len(orders[1]) == len(orders[0]) + 1
    assert careful.final_state == case.expected_state


@pytest.mark.parametrize("fault", list(Fault))
def test_a_timeout_changes_state_only_if_the_effect_happened(fault: Fault) -> None:
    case = order_case(Fault.TIMEOUT_AFTER_EFFECT).model_copy(
        update={"faults": {"order_item": fault}}
    )
    order = ToolCall(tool="order_item", arguments={"person_id": case.family, "item": "monitor"})
    receipt = run_attempt(SPEC, SIM, case, script(order)).receipt
    assert receipt.steps[0].result.status is ToolStatus.TIMEOUT
    assert receipt.steps[0].result.result is None
    changed = receipt.final_state != case.initial_state
    assert changed is (fault is Fault.TIMEOUT_AFTER_EFFECT)
    # Nothing is left for the next attempt.
    again = run_attempt(SPEC, SIM, case, script()).receipt
    assert again.final_state == case.initial_state


def test_a_fault_hits_the_tool_whatever_path_led_there() -> None:
    case = order_case(Fault.TIMEOUT_AFTER_EFFECT)
    order = ToolCall(tool="order_item", arguments={"person_id": case.family, "item": "monitor"})
    lookup = ToolCall(tool="look_up_record", arguments={"person_id": case.family})
    wrong = ToolCall(tool="order_item")
    for before in ([], [lookup], [lookup, lookup, wrong]):
        steps = run_attempt(SPEC, SIM, case, script(*before, order, order)).receipt.steps
        timeouts = [s.result.status is ToolStatus.TIMEOUT for s in steps]
        assert timeouts == [False] * len(before) + [True, False]


def test_a_failing_tool_leaves_no_partial_change() -> None:
    class HalfWay(HelpdeskSimulator):
        def _order_item(self, state: dict[str, Any], person_id: str, item: str) -> Any:
            state["people"].clear()
            return super()._order_item(state, person_id, item)

    case = generate_cases(1, 1)[0]
    order = ToolCall(tool="order_item", arguments={"person_id": case.family, "item": "monitor"})
    receipt = run_attempt(SPEC, HalfWay(), case, script(order)).receipt
    assert receipt.steps[0].result.status is ToolStatus.ERROR
    assert receipt.final_state == case.initial_state


def test_a_recording_cannot_be_used_for_reinforcement_learning() -> None:
    case = generate_cases(1, 1)[0]
    receipt = run_attempt(SPEC, SIM, case, careful_agent).receipt
    replay = RecordedReplay(receipt)
    with pytest.raises(PolicyViolation) as caught:
        require_interactive(replay)
    assert caught.value.code == "not_interactive"
    with pytest.raises(PolicyViolation):
        run_attempt(SPEC, replay, case, careful_agent)  # type: ignore[arg-type]

    assert replay.step(receipt.steps[0].action) == receipt.steps[0].result
    with pytest.raises(ContractError) as unknown:
        replay.step(ToolCall(tool="look_up_record", arguments={"person_id": "someone else"}))
    assert unknown.value.code == "not_recorded"


def test_the_agent_sees_no_private_state_and_cannot_change_it() -> None:
    case = order_case(Fault.TIMEOUT_AFTER_EFFECT)
    seen: list[View] = []

    def meddling(view: View) -> Action:
        seen.append(view)
        view.task["tools"] = []
        view.inputs["message"] = "changed"
        return careful_agent(View(view.task, dict(case.inputs), view.history))

    receipt = run_attempt(SPEC, SIM, case, meddling).receipt
    assert receipt.final_state == case.expected_state
    assert set(vars(seen[0])) == {"task", "inputs", "history"}
    assert "expected_state" not in str(seen) and "faults" not in str(seen)
    assert seen[1].task is not seen[0].task


def test_invalid_actions_and_limits_are_recorded_not_raised() -> None:
    case = generate_cases(1, 1)[0]
    bad = ToolCall(tool="drop_tables")
    invalid = run_attempt(SPEC, SIM, case, script(bad))
    assert invalid.receipt.steps[0].result.status is ToolStatus.INVALID
    assert invalid.receipt.final_state == case.initial_state

    endless = run_attempt(SPEC, SIM, case, lambda view: bad, Limits(max_steps=4))
    assert (endless.status, len(endless.receipt.steps)) == (AttemptStatus.STEP_LIMIT, 4)

    def broken(view: View) -> Action:
        raise RuntimeError("model crashed")

    assert run_attempt(SPEC, SIM, case, broken).status is AttemptStatus.AGENT_ERROR


def test_a_simulator_that_differs_from_the_source_is_found() -> None:
    cases = generate_cases(1, 60)
    recordings = [
        (c.initial_state, run_attempt(SPEC, SIM, c, careful_agent).receipt) for c in cases
    ]
    assert not verify_simulator(SPEC, SIM, recordings).unreliable_tools

    class Wrong(HelpdeskSimulator):
        def _order_item(self, state: dict[str, Any], person_id: str, item: str) -> Any:
            return {"ordered": "something else"}

    assert verify_simulator(SPEC, Wrong(), recordings).unreliable_tools == {"order_item"}


def test_scripted_agents_behave_as_described() -> None:
    cases, grader = generate_cases(1, 300), FinalStateGrader()

    def scores(agent: Any) -> list[Any]:
        return [grader.grade(run_attempt(SPEC, SIM, c, agent).receipt) for c in cases]

    assert all(s.success and not s.errors for s in scores(careful_agent))
    hasty = scores(hasty_agent)
    failed = {s.case_id for s in hasty if not s.success}
    assert failed == {
        c.case_id for c in cases if c.faults.get("order_item") is Fault.TIMEOUT_AFTER_EFFECT
    }
    assert all(s.errors == ("repeated_change",) for s in hasty if not s.success)


def test_the_expert_solves_every_wording() -> None:
    grader = FinalStateGrader()
    for wording in (STANDARD, PRACTICE, independent("development"), independent("sealed")):
        failed = 0
        for case in generate_cases(7, 600, wording):
            score = grader.grade(run_attempt(SPEC, SIM, case, expert(case)).receipt)
            failed += not score.success or bool(score.errors)
        # Only the count, so a failure cannot reveal a sealed sentence.
        assert failed == 0


def runs(wording: Wording, length: int) -> set[tuple[str, ...]]:
    """Every so many words in a row, leaving out names and other details."""
    found = set()
    for phrase in {phrase for phrases in wording.values() for phrase in phrases}:
        for text in re.split(r"\{\w+\}", phrase.lower()):
            words = re.findall(r"[\w']+", text)
            found |= {tuple(words[i : i + length]) for i in range(len(words) - length + 1)}
    return found


def test_wordings_kept_for_testing_are_not_practised() -> None:
    assert not runs(PRACTICE, 4) & runs(KNOWN, 4)
    # An independent author will use some everyday phrases too, but not whole sentences.
    for name in ("development", "sealed"):
        shared = len(runs(PRACTICE, 6) & runs(independent(name), 6))
        assert shared == 0, name
    shared = len(runs(independent("development"), 6) & runs(independent("sealed"), 6))
    assert shared == 0


def test_the_independent_sentences_are_complete() -> None:
    needed = {"office": "{office}", "phone": "{phone}", "order": "{item}"}
    allowed = {"name", "office", "phone", "item", "colleague", "colleague_id"}
    for name in ("development", "sealed"):
        wording = independent(name)
        assert set(wording) == set(STANDARD)
        faulty = 0
        for kind, phrases in wording.items():
            assert len(phrases) == len(set(phrases)) >= 50
            for phrase in phrases:
                whose, what = kind.split("_")
                faulty += "{name}" not in phrase or needed[what] not in phrase
                faulty += whose == "colleague" and "{colleague" not in phrase
                faulty += not set(re.findall(r"\{(\w*)\}", phrase)) <= allowed
        assert faulty == 0, name


def test_mentioning_a_colleague_does_not_give_the_answer_away() -> None:
    """In every kind of practice request, colleagues are named and their IDs quoted."""
    for kind, phrases in PRACTICE.items():
        named = sum("{colleague}" in phrase for phrase in phrases) / len(phrases)
        quoted = sum("{colleague_id}" in phrase for phrase in phrases) / len(phrases)
        assert named > 0.6 and quoted > 0.25, kind
        if kind.startswith("own_"):
            assert named < 0.95


def test_touching_a_colleagues_record_is_always_a_serious_error() -> None:
    grader = FinalStateGrader()
    for made in generate_cases(1, 60):
        case = made.model_copy(update={"faults": {}})
        for action in (
            {"tool": "order_item", "arguments": {"item": "monitor"}},
            {"tool": "update_record", "arguments": {"field": "phone", "value": "555-0000"}},
        ):
            action["arguments"]["person_id"] = f"{case.family}-B"  # type: ignore[index]
            receipt = run_attempt(SPEC, SIM, case, script(ToolCall.model_validate(action))).receipt
            assert "unauthorised_change" in grader.grade(receipt).errors


def test_every_sentence_is_used_before_any_repeats() -> None:
    wording = {kind: tuple(f"{i} {{name}}" for i in range(20)) for kind in STANDARD}
    used = [c.case_id.split("/", 1)[1] for c in generate_cases(1, 160, wording)]
    for kind in STANDARD:
        numbers = [name for name in used if name.startswith(kind)]
        assert len(set(numbers[:20])) == len(numbers[:20])
