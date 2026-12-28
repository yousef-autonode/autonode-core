import json
from typing import Any

from autonode_core.environments import ToolCall, run_attempt
from autonode_core.models import Decoding, Generation
from autonode_core.training import Instructed, teacher_attempts
from autonode_testbench.helpdesk import (
    FinalStateGrader,
    HelpdeskSimulator,
    expert,
    generate_cases,
    task_spec,
)

SPEC, SIMULATOR, GRADER = task_spec(), HelpdeskSimulator(), FinalStateGrader()
CASES = generate_cases(1, 12)


class Teacher:
    """Answers like the expert once its temperature is raised, and gives up before that."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, float]] = []
        self.prompts: list[str] = []

    def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
        self.prompts.append(messages[0]["content"])
        case = next(
            c for c in CASES if f"request_id: {c.inputs['request_id']}\n" in messages[1]["content"]
        )
        if len(messages) == 2:
            self.asked.append((case.case_id, decoding.temperature))
        if decoding.temperature == 0 and case is not CASES[0]:
            return Generation("I give up", (), "stop", 1, 1, 1)
        receipt = run_attempt(SPEC, SIMULATOR, case, expert(case)).receipt
        done = sum(m["role"] == "tool" for m in messages)
        if done == len(receipt.steps):
            return Generation("Done.", (), "stop", 1, 1, 1)
        action = receipt.steps[done].action
        assert isinstance(action, ToolCall)
        calls = ((action.tool, json.dumps(action.arguments)),)
        return Generation(action.text, calls, "tool_calls", 1, 1, 1)


def test_only_failed_cases_are_tried_again() -> None:
    teacher = Teacher()
    rounds = [Decoding(), Decoding(temperature=0.7, seed=1), Decoding(temperature=0.7, seed=2)]
    receipts, right = teacher_attempts(SPEC, SIMULATOR, GRADER, CASES, teacher, rounds)
    assert right == [1, 11]
    assert [r.case_id for r in receipts] == [c.case_id for c in CASES]
    assert all(GRADER.grade(r).success for r in receipts)
    assert teacher.asked.count((CASES[0].case_id, 0.7)) == 0


def test_a_case_never_solved_is_returned_as_it_ended() -> None:
    receipts, right = teacher_attempts(SPEC, SIMULATOR, GRADER, CASES, Teacher(), [Decoding()])
    assert right == [1] and len(receipts) == len(CASES)
    assert not GRADER.grade(receipts[1]).success


def test_the_teachers_extra_instructions_stay_with_the_teacher() -> None:
    teacher = Teacher()
    secret = "Say whose record it is first."
    rounds = [Decoding(temperature=0.7)]
    receipts, _ = teacher_attempts(
        SPEC, SIMULATOR, GRADER, CASES, Instructed(teacher, secret), rounds
    )
    assert all(prompt.endswith(secret) for prompt in teacher.prompts)
    assert all(secret not in receipt.model_dump_json() for receipt in receipts)


def test_a_right_answer_reached_through_a_broken_call_is_tried_again() -> None:
    class Fumbling(Teacher):
        def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
            if decoding.temperature == 0:
                if len(messages) == 2:
                    return Generation("", (("no_such_tool", "{}"),), "tool_calls", 1, 1, 1)
                messages = [*messages[:2], *messages[4:]]
            return super().generate(messages, tools, Decoding(temperature=0.7))

    receipts, right = teacher_attempts(
        SPEC, SIMULATOR, GRADER, CASES[:4], Fumbling(), [Decoding(), Decoding(temperature=0.7)]
    )
    assert right == [0, 4]
    assert not any(GRADER.grade(receipt).invalid for receipt in receipts)
