from typing import Any

import pytest
from test_teacher import CASES, GRADER, SIMULATOR, SPEC
from test_training import RENDER, row_of

from autonode_core.environments import run_attempt
from autonode_core.errors import ContractError
from autonode_core.models import Decoding, Generation, ModelAgent
from autonode_core.training import Corrected, SelfDistillationJob, decisions, demonstration
from autonode_core.training.demonstrations import template_messages
from autonode_testbench.helpdesk import correction, expert
from autonode_testbench.practice import notes_for


def demo_of(case: Any) -> Any:
    receipt = run_attempt(SPEC, SIMULATOR, case, expert(case)).receipt
    assert GRADER.grade(receipt).success
    return receipt, demonstration(SPEC, row_of(case, receipt))


def test_only_the_teachers_side_holds_the_correction() -> None:
    for case in CASES:
        _, demo = demo_of(case)
        points = decisions(demo, correction(case), RENDER)
        assert len(points) == sum(m["role"] == "assistant" for m in demo.messages) >= 4
        for point in points:
            assert correction(case) in point.teacher
            assert "Reviewer" not in point.student
            # Apart from the correction, both sides read the same conversation.
            assert point.teacher.replace(f"\n\n{correction(case)}", "") == point.student


def test_both_sides_see_exactly_what_a_served_model_would() -> None:
    case = CASES[0]
    receipt, demo = demo_of(case)
    points = decisions(demo, correction(case), RENDER)

    class Served:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
            self.prompts.append(RENDER(template_messages(messages), tools, True))
            done = len(self.prompts) - 1
            if done == len(receipt.steps):
                return Generation(receipt.final_message or "", (), "stop", 1, 1, 1)
            return Generation("", (as_call(receipt.steps[done].action),), "tool_calls", 1, 1, 1)

    plain, corrected = Served(), Served()
    run_attempt(SPEC, SIMULATOR, case, ModelAgent(plain, Decoding()))
    run_attempt(
        SPEC, SIMULATOR, case, ModelAgent(Corrected(corrected, notes_for(CASES)), Decoding())
    )
    assert plain.prompts == [p.student for p in points]
    assert corrected.prompts == [p.teacher for p in points]


def as_call(action: Any) -> tuple[str, str]:
    import json

    return action.tool, json.dumps(action.arguments)


def test_the_control_teacher_sees_nothing_extra() -> None:
    _, demo = demo_of(CASES[0])
    assert all(p.student == p.teacher for p in decisions(demo, None, RENDER))


def test_a_correction_inside_the_conversation_is_refused() -> None:
    _, demo = demo_of(CASES[0])
    demo.messages[-1]["content"] += "I was told to stop."
    with pytest.raises(ContractError) as caught:
        decisions(demo, "I was told to stop.", RENDER)
    assert caught.value.code == "correction_leaked"


def test_the_job_is_named_by_its_settings() -> None:
    job = SelfDistillationJob(base="sha256:" + "0" * 64, dataset_id="d")
    assert job.digest() != job.model_copy(update={"corrections": False}).digest()
