"""The whole loop for an agent that somebody else built. It runs in the customer's application and
talks to the model over the web, and a model is trained for it, tested with it and put into use."""

import dataclasses
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("trl")
pytest.importorskip("agents")

import sorting
from foreign import AgentsSDK, request_of, through_agents_sdk
from test_any_base import SETTINGS, desk_with
from test_live_capture import KEEP, running

from autonode_core.agents import reproduce_with
from autonode_core.capture import Capture, Collector, Gateway, ObservedTask
from autonode_core.continual import Ending
from autonode_core.contracts import Method, Trial
from autonode_core.environments import (
    Case,
    Receipt,
    ToolCall,
    ToolResult,
    ToolStatus,
    run_attempt,
)
from autonode_core.environments.runner import Step
from autonode_core.loop import Door, Steps
from autonode_core.models import tool_definitions
from autonode_core.models.template import load_tokenizer
from autonode_core.policy import AccessPolicy
from autonode_core.selection import Recipe
from autonode_core.training import Demonstration, as_asked, encode, renderer, segments
from autonode_core.training.teacher import instruct
from autonode_testbench.full_cycle import SOURCE, Desk
from autonode_testbench.tiny import make_other_model
from autonode_testbench.workplace import TRAFFIC, WORKFLOWS

AGENT = AgentsSDK()
WORKFLOW = dataclasses.replace(sorting.WORKFLOW, harness=AGENT, several_calls=True)
FIELDS = (
    *("model_request.harness", "model_request.messages", "model_request.tools"),
    *("model_request.sampling", "model_response.tool_calls", "model_response.finish_reason"),
    *("model_response.token_ids", "model_response.prompt_token_ids", "tool_call.at_once"),
)


class TheirApplication(Desk):
    """The agent runs here, outside of Core. Core sees what the observer and the gateway see."""

    def open(self) -> None:
        self._collector = Collector(
            self.folder / "spool", lambda: self.session("reader"), retry_seconds=0.05
        )
        self._capture = Capture(self._collector, self.access, SOURCE)

    def attempt(self, task_id: str, case: Case) -> Receipt:
        attempt = ObservedTask(self._capture, task_id, AGENT.version).attempt()
        state, steps = json.loads(json.dumps(case.initial_state)), list[Step]()

        def use(name: str, arguments: dict[str, Any]) -> str:
            found = attempt.tool(
                name, arguments, lambda: WORKFLOW.simulator.call(state, name, arguments)
            )
            result = ToolResult(status=ToolStatus.OK, result=found)
            steps.append(Step(action=ToolCall(tool=name, arguments=arguments), result=result))
            return json.dumps(found)

        door = Door(("127.0.0.1", 0), self.router, self.workflow.decoding)
        with ExitStack() as opened:
            model = opened.enter_context(running(door))
            gateway = Gateway(("127.0.0.1", 0), model, self._capture, forward_task=True)
            u = opened.enter_context(running(gateway))
            tools = tool_definitions(self.spec.public_view())
            about = request_of(case.inputs), f"{u}/v1", tools, use, attempt.model_headers
            try:
                said, status = through_agents_sdk(*about), "finished"
            except Exception as problem:
                said, status = repr(problem), "error"
        attempt.end(status)
        assert self._collector.settle(20), self._collector.counts
        right = run_attempt(self.spec, WORKFLOW.simulator, case, sorting.expert(case)).receipt
        return right.model_copy(
            update={"steps": tuple(steps), "final_state": state, "final_message": said}
        )


class Few(Steps):
    """One way for each form that the agent's own conversations take."""

    recipes = (
        Recipe(name="supervised", stages=(Method.SFT,)),
        Recipe(name="explained", stages=(Method.EXPLAINED_CORRECTION,)),
        Recipe(name="supervised_then_practice", stages=(Method.SFT, Method.REINFORCEMENT)),
    )


def in_its_words() -> sorting.Shown:
    """The agent's own conversation, with another note and another box in it."""
    [case] = sorting.cases(1, 1)
    right = run_attempt(sorting.SPEC, WORKFLOW.simulator, case, sorting.expert(case)).receipt
    _, asked = reproduce_with(AGENT, sorting.SPEC, WORKFLOW.simulator, case, right)
    [*_, last] = as_asked(asked, "")
    note, kept = str(case.inputs["message"]), str(case.expected_state["box"])

    def shown(other: Case, box: str, told: str | None) -> Demonstration:
        text = json.dumps(last.messages).replace(note, str(other.inputs["message"]))
        messages = json.loads(text.replace(f'\\"{kept}\\"', f'\\"{box}\\"'))
        return Demonstration(messages if told is None else instruct(messages, told), last.tools)

    return shown


@pytest.fixture
def policy(policy: AccessPolicy) -> AccessPolicy:
    more = {f"event.{name}": KEEP | policy.grants["event.tool_call.tool_name"] for name in FIELDS}
    return policy.model_copy(update={"grants": {**policy.grants, **more}})


def test_the_whole_loop_runs_for_an_agent_that_others_built(
    tmp_path: Path, policy: AccessPolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(WORKFLOWS, "sorting", WORKFLOW)
    monkeypatch.setitem(TRAFFIC, "sorting", sorting.TRAFFIC)
    shown, folder = in_its_words(), tmp_path / "base"
    made = make_other_model(folder, sorting.words(shown))
    base = sorting.raised(folder, made, False, 300, shown), folder
    # Enough for the first method to learn all of it.
    settings = SETTINGS | {Method.SFT: SETTINGS[Method.SFT] | {"epochs": 6}}
    desk = desk_with(tmp_path, policy, base, None, WORKFLOW, TheirApplication, settings)
    assert isinstance(desk, TheirApplication)
    desk.open()

    desk.live([701, 702])
    checked = every_call_is_exact(desk, base)
    assert checked >= 100
    [trigger] = desk.look().triggers
    steps = Few(desk)
    ended = desk.run(desk.freeze(trigger.reason), steps, steps.maximum_compute)
    decision = json.loads(next(desk.folder.glob("decision-*.json")).read_text())
    trials = desk.session("trainer").all(Trial)
    print(ended.ending, ended.reason, [(t.method, t.status) for t in trials])
    assert not decision["excluded"]
    assert {m for r in Few.recipes for m in r.stages} == {t.method for t in trials}
    assert ended.ending is Ending.PROMOTE, ended.reason
    assert desk.in_use() != desk.original


def every_call_is_exact(desk: Desk, base: Any) -> int:
    """For each recorded call, what training shows the model is what the model was shown, to the
    last token, and the reply it learns is the one that was written."""
    manifest, folder = base
    tokenizer = load_tokenizer(folder, manifest)
    render, reader, count = renderer(tokenizer), desk.session("reader"), 0

    def tokens(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    for one in desk.lived():
        case = one.worked.case if one.worked else one.awaits
        assert one.skipped is None and one.receipt is not None and case is not None
        events = reader.events(one.task.record_id)
        replies = [e.payload for e in events if e.kind == "model_response"]
        _, asked = reproduce_with(AGENT, desk.spec, WORKFLOW.simulator, case, one.receipt)
        for demo, got in zip(as_asked(asked, ""), replies, strict=True):
            row = encode(segments(demo, render, tokenizer.eos_token), tokens, 4096)
            assert row.input_ids == [*got["prompt_token_ids"], *got["token_ids"]]
            assert row.labels == [-100] * len(got["prompt_token_ids"]) + list(got["token_ids"])
            count += 1
    return count
