"""Work done through agents that other people built, from live work to training examples."""

import json
import re
import sys
import time
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("agents")
pytest.importorskip("smolagents")

from foreign import AgentsSDK, Smol, request_of, through_agents_sdk
from test_live_capture import KEEP, START, running
from test_rollouts import Model
from test_training import END, RENDER, Tokens

from autonode_core.agents import Process, Visit, harness, lead, reproduce_with, run_harness
from autonode_core.agents.harness import PATIENCE, asked_of
from autonode_core.capture import Capture, Collector, Gateway, Observer
from autonode_core.contracts import Outcome, PrivateEvidence, Provenance
from autonode_core.environments import (
    AttemptStatus,
    Case,
    Limits,
    Receipt,
    ToolCall,
    ToolFailure,
    ToolResult,
    ToolStatus,
    run_attempt,
)
from autonode_core.errors import ContractError
from autonode_core.evaluation import grade
from autonode_core.loop.evidence import AFTER, BEFORE, OTHER_AGENT, OTHERWISE, UNSEEN, Lived, relive
from autonode_core.loop.examples import record_examples
from autonode_core.models import Decoding, EngineError, Generation, ModelAgent, run_cases
from autonode_core.models.agent import template_messages, template_tools
from autonode_core.models.chat_http import ChatHTTP
from autonode_core.models.exact import Exact
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger
from autonode_core.training import as_asked, collect, decisions, encode, explained, segments
from autonode_core.training.rollouts import stretches
from autonode_core.training.teacher import Corrected
from autonode_testbench.helpdesk import expert, generate_cases
from autonode_testbench.workplace import WORKFLOWS

WORK = WORKFLOWS["helpdesk"]
SPEC, SIMULATOR = WORK.spec, WORK.simulator
CASES = generate_cases(5, 12)
AGENTS = (AgentsSDK(), Smol())
SEVERAL = Decoding(several_calls=True)


def by_expert(case: Case) -> Receipt:
    return run_attempt(SPEC, SIMULATOR, case, expert(case)).receipt


class Scripted:
    """A model that says these things one after the other."""

    def __init__(self, *said: tuple[str, Sequence[tuple[str, dict[str, Any]]]]) -> None:
        self.said, self.asked = list(said), list[Any]()

    def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
        self.asked.append((messages, tools))
        text, calls = self.said.pop(0)
        made = tuple((name, json.dumps(arguments)) for name, arguments in calls)
        return Generation(text, made, "tool_calls" if made else "stop", 1, 1, 1.0)


def as_said(receipt: Receipt) -> list[tuple[str, list[tuple[str, dict[str, Any]]]]]:
    steps = [(s.action.text, [(s.action.tool, dict(s.action.arguments))]) for s in receipt.steps]
    return [*steps, (receipt.final_message or "", [])]


@pytest.mark.parametrize("agent", AGENTS, ids=lambda agent: agent.version)
def test_an_expert_answer_becomes_what_the_agent_would_have_shown(agent: Any) -> None:
    for case in CASES:
        right = by_expert(case)
        result, asked = reproduce_with(agent, SPEC, SIMULATOR, case, right)
        assert result.receipt.final_state == case.expected_state
        assert [s.action.tool for s in result.receipt.steps] == [s.action.tool for s in right.steps]
        demos = as_asked(asked, "request")
        assert len(demos) == len(right.steps) + 1
        for demo, one in zip(demos, asked, strict=True):
            # The model learns its own reply, after exactly the text that the agent sent.
            pieces = segments(demo, RENDER, END)
            shown = RENDER(template_messages(one.messages), template_tools(one.tools) or [], True)
            assert [learned for _, learned in pieces] == [False, True]
            assert pieces[0][0] == shown
            trained = encode(pieces, Tokens(), 100_000)
            assert sum(label >= 0 for label in trained.labels) > 0
        # Its own words, not those of Core's agent.
        assert SPEC.instructions not in json.dumps(asked[0].messages)


def test_the_same_replies_are_only_good_for_the_same_conversation() -> None:
    case = CASES[0]
    engine = Scripted(*as_said(by_expert(case)))
    done, asked = run_harness(SPEC, SIMULATOR, case, AgentsSDK(), engine, SEVERAL)
    assert [r.asked for r in done.receipt.replies] == [one.digest for one in asked]
    again, _ = reproduce_with(AgentsSDK(), SPEC, SIMULATOR, case, done.receipt)
    assert again.receipt == done.receipt

    class Reworded(AgentsSDK):
        def run(self, visit: Visit) -> str:
            visit.inputs = {**visit.inputs, "today": "Friday"}
            return super().run(visit)

    with pytest.raises(ContractError, match="something else"):
        reproduce_with(Reworded(), SPEC, SIMULATOR, case, done.receipt)


def test_the_names_of_calls_do_not_make_another_conversation() -> None:
    def talk(name: str, result: str = "ok") -> str:
        call = {"id": name, "type": "function", "function": {"name": "a", "arguments": "{}"}}
        said = {"role": "assistant", "content": None, "tool_calls": [call]}
        return asked_of([said, {"role": "tool", "tool_call_id": name, "content": result}], [])

    assert talk("x") == talk("y") != talk("x", "no")


def test_messages_reach_the_template_as_the_server_hands_them_over() -> None:
    """Compared with vLLM 0.35.0's own code when this was written."""
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "[1]"}}
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    sent: list[dict[str, Any]] = [
        {"role": "system", "content": parts},
        {"role": "user", "content": "hi", "name": "bo", "extra": 1},
        {"role": "assistant", "content": None, "refusal": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c", "content": parts},
        {"role": "assistant", "content": "ok", "tool_calls": [], "reasoning": "hm"},
        {"role": "assistant", "content": "", "refusal": "no"},
        {"role": "assistant", "content": [{"type": "refusal", "refusal": "never"}]},
    ]
    assert template_messages(sent) == [
        {"role": "system", "content": "a\nb"},
        {"role": "user", "content": "hi", "name": "bo"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{**call, "function": {"name": "f", "arguments": {}}}],
        },
        {"role": "tool", "tool_call_id": "c", "content": "a\nb"},
        {"role": "assistant", "content": "ok", "reasoning": "hm", "reasoning_content": "hm"},
        {"role": "assistant", "content": "no"},
        {"role": "assistant", "content": "never"},
    ]


# Several tools at once


def two_lookups(case: Case) -> Scripted:
    first, second, *rest = as_said(by_expert(case))
    return Scripted(("Let me look.", [*first[1], *second[1]]), *rest)


@pytest.mark.parametrize("own", [True, False])
def test_several_tools_in_one_reply(own: bool) -> None:
    case = CASES[0]
    if own:
        agent = ModelAgent(two_lookups(case), SEVERAL)
        receipt = run_attempt(SPEC, SIMULATOR, case, agent).receipt
        last = agent._messages
        assert [m["role"] for m in last[:5]] == ["system", "user", "assistant", "tool", "tool"]
        assert len(last[2]["tool_calls"]) == 2
    else:
        done, asked = run_harness(SPEC, SIMULATOR, case, AgentsSDK(), two_lookups(case), SEVERAL)
        receipt = done.receipt
        assert len(asked) == len(receipt.steps)
        again, _ = reproduce_with(AgentsSDK(), SPEC, SIMULATOR, case, receipt)
        assert again.receipt.final_state == receipt.final_state
    assert receipt.final_state == case.expected_state
    assert [step.action.at_once for step in receipt.steps][:3] == [False, True, False]
    assert [step.action.text for step in receipt.steps][:2] == ["Let me look.", ""]


def test_several_tools_in_one_reply_are_learned_as_one_turn(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    grants = {
        **policy.grants,
        "event.tool_call.at_once": policy.grants["event.tool_call.tool_name"],
    }
    policy = policy.model_copy(update={"grants": grants})
    case = CASES[0]
    receipt = run_attempt(SPEC, SIMULATOR, case, ModelAgent(two_lookups(case), SEVERAL)).receipt
    work = (SPEC, SIMULATOR, WORK.reward)
    made = record_examples(
        *(ledger, policy, tmp_path, work, WORK.duplicate_on, [(case, receipt)]),
        Provenance(source="test", producer="test"),
    )
    [demo] = made.demonstrations
    assert len(demo.messages[2]["tool_calls"]) == 2
    assert [m["role"] for m in demo.messages[3:5]] == ["tool", "tool"]


# Several conversations


def handing_over(case: Case) -> Scripted:
    return Scripted(("", [("transfer_to_doer", {})]), *as_said(by_expert(case)))


def test_work_that_one_agent_hands_to_another() -> None:
    case, agent = CASES[0], AgentsSDK(hands_over=True)
    done, asked = run_harness(SPEC, SIMULATOR, case, agent, handing_over(case), SEVERAL)
    assert done.receipt.final_state == case.expected_state
    first, second = asked[0].messages[0]["content"], asked[1].messages[0]["content"]
    assert first != second
    _, again = reproduce_with(agent, SPEC, SIMULATOR, case, done.receipt)
    assert [one.digest for one in again] == [one.digest for one in asked]
    # An expert's steps do not say who does what, so nothing is made up about it.
    with pytest.raises(ContractError, match="does not offer"):
        reproduce_with(agent, SPEC, SIMULATOR, case, by_expert(case))


def test_calls_are_put_together_only_where_nothing_was_rewritten() -> None:
    main = ([1, 2], [3], [-0.1])
    after = ([1, 2, 3, 4], [5], [-0.2])
    helper = ([9, 8], [7], [-0.3])
    shortened = ([1, 2, 6], [5], [-0.4])
    found = stretches([main, helper, after, shortened])
    assert [(s.prompt_ids, s.completion_ids, s.written) for s in found] == [
        ([1, 2], [3, 4, 5], [1, 0, 1]),
        ([9, 8], [7], [1]),
        ([1, 2, 6], [5], [1]),
    ]
    assert found[0].logprobs == [-0.1, 0.0, -0.2]


class Foreign(Model):
    """The expert behind a request, whatever words it comes in."""

    def reply(self, shown: str) -> str:
        return super().reply(shown.replace("- request_id", "request_id"))


@pytest.mark.parametrize("agent", AGENTS[:1], ids=lambda agent: agent.version)
def test_practice_holds_the_very_tokens_of_every_call(agent: Any) -> None:
    model = Foreign()
    from test_rollouts import CASES as practised

    shown: list[list[int]] = []

    def sample(prompts: list[list[int]]) -> Any:
        shown.extend(prompts)
        return model.sample(prompts)

    about = SPEC, SIMULATOR, WORK.reward, practised[:4]
    found = collect(*about, sample, model.codec, 3, harness=agent, several_calls=True)
    assert all(one.score.success and one.conversations == 1 for one in found), found[0].receipt
    for one in found:
        whole = one.prompt_ids + one.completion_ids
        prompts = [p for p in shown if p == whole[: len(p)]]
        assert len(prompts) == len(one.receipt.steps) + 1
        starts = [i for i, w in enumerate(one.written) if w and (not i or not one.written[i - 1])]
        assert {len(p) for p in prompts} == {len(one.prompt_ids) + start for start in starts}


# Whose fault it was


class Breaking(AgentsSDK):
    def run(self, visit: Visit) -> str:
        raise ValueError("no such setting")


def test_an_agent_that_breaks_fails_its_attempt_and_a_server_that_breaks_stops_the_work() -> None:
    case = CASES[0]
    done, _ = run_harness(SPEC, SIMULATOR, case, Breaking(), Scripted(), SEVERAL)
    assert done.status is AttemptStatus.AGENT_ERROR and "no such setting" in str(done.error)
    assert not grade(WORK.grader, done.receipt).success

    class Down:
        def generate(self, *_: Any) -> Generation:
            raise EngineError("engine_unavailable", "gone")

    with pytest.raises(EngineError):
        run_harness(SPEC, SIMULATOR, case, AgentsSDK(), Down(), SEVERAL)


@pytest.mark.parametrize("failures", [2, 3])
def test_an_agent_that_does_not_start_says_nothing_about_the_model(
    failures: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(harness, "BETWEEN_TRIES", 0)
    started = []

    class Hiccup(AgentsSDK):
        def run(self, visit: Visit) -> str:
            started.append(visit)
            if len(started) <= failures:
                raise RuntimeError("the container did not start")
            return super().run(visit)

    engine = Scripted(*as_said(by_expert(CASES[0])))
    work = SPEC, SIMULATOR, CASES[:1], engine, SEVERAL
    if failures < harness.TRIES:
        run = run_cases(*work, harness=Hiccup())
        assert grade(WORK.grader, run.receipts[0]).success and len(started) == 3
    else:
        with pytest.raises(ContractError, match="did not start"):
            run_cases(*work, harness=Hiccup())


def test_an_agent_is_never_told_what_core_calls_the_case() -> None:
    from autonode_core.agents.openenv import application

    class Nosy(AgentsSDK):
        def run(self, visit: Visit) -> str:
            seen.append(repr(visit))
            pytest.importorskip("openenv")
            from starlette.testclient import TestClient

            with TestClient(application(visit)) as there:
                seen.extend((there.post("/reset", json={}).text, there.get("/state").text))
            box = Process("x", (sys.executable, "-c", TELLS), seconds=60)
            seen.append(box.run(visit))
            return "done"

    names = []
    for name in ("helpdesk", "invoices"):
        work, seen = WORKFLOWS[name], list[str]()
        for case in [worked.case for worked in work.practice(3)][:3]:
            run_harness(work.spec, work.simulator, case, Nosy(), Scripted(), SEVERAL)
            told = " ".join(seen)
            # The request itself is theirs to read.
            for value in case.inputs.values():
                told = told.replace(str(value), "")
            # What the tools are called is the same for every case.
            public = json.dumps(work.spec.public_view())
            kinds = {case.family, *case.slices}
            hidden = {case.case_id, *(kind for kind in kinds if kind not in public)}
            assert len(hidden) > 1 and not [one for one in hidden if one in told]
            assert json.dumps(case.expected_state) not in told
            names.append(re.findall("attempt='([0-9a-f]{32})'", told)[-1])
            seen.clear()
    assert len(set(names)) == 6


TELLS = "import json, os, sys; print(sys.stdin.read(), dict(os.environ), os.getcwd(), os.listdir())"


def test_an_agent_that_goes_in_circles_is_stopped() -> None:
    case = CASES[0]
    look = ("look_up_request", {"request_id": case.inputs["request_id"]})
    endless = Scripted(*[("", [look])] * 50)
    limits = Limits(max_steps=4)
    done, asked = run_harness(SPEC, SIMULATOR, case, AgentsSDK(), endless, SEVERAL, limits)
    assert done.status is AttemptStatus.STEP_LIMIT and len(done.receipt.steps) == 4
    assert len(asked) <= 5


def test_an_agent_that_takes_too_long_is_stopped() -> None:
    class Slow(AgentsSDK):
        def run(self, visit: Visit) -> str:
            time.sleep(30)
            return "late"

    done, _ = run_harness(SPEC, SIMULATOR, CASES[0], Slow(seconds=0.3), Scripted(), SEVERAL)
    assert done.status is AttemptStatus.AGENT_ERROR and "too long" in str(done.error)


# Notes and explanations


def test_a_note_reaches_the_model_and_no_example() -> None:
    from autonode_core.agents.harness import opening

    case = CASES[0]
    engine = Scripted(*as_said(by_expert(case)))
    told = Corrected(engine, {opening(case): "Mind the office."})
    run = run_cases(SPEC, SIMULATOR, [case], told, SEVERAL, harness=AgentsSDK())
    assert all("Mind the office." in json.dumps(messages) for messages, _ in engine.asked)
    _, asked = reproduce_with(AgentsSDK(), SPEC, SIMULATOR, case, run.receipts[0])
    assert "Mind the office." not in json.dumps([one.messages for one in asked])
    for demo in as_asked(asked, opening(case)):
        [point] = decisions(demo, "Mind the office.", RENDER)
        assert "Mind the office." in point.teacher and "Mind the office." not in point.student


def test_an_explained_correction_in_the_agents_own_words() -> None:
    from autonode_core.loop.steps import led_through

    case = next(
        c for c in CASES if any(s.action.tool == "update_record" for s in by_expert(c).steps)
    )
    right = by_expert(case)
    place = next(i for i, s in enumerate(right.steps) if s.action.tool == "update_record")
    arguments = {**right.steps[place].action.arguments, "value": "Z-000"}
    wrong = right.steps[place].model_copy(
        update={"action": ToolCall(tool="update_record", arguments=arguments)}
    )
    began = time.monotonic()
    [*looks, demo] = explained(
        SPEC,
        case.inputs,
        ([*right.steps[:place], wrong], "done"),
        (right.steps, right.final_message),
        "That is not what they wrote.",
        lambda tool: not tool.startswith("look"),
        led_through(AgentsSDK(), SPEC, SIMULATOR, case),
    )
    # The runner does not wait for the step that was stopped.
    assert time.monotonic() - began < PATIENCE
    assert not looks
    last = demo.messages[-1]
    assert last["content"].startswith("That is not what they wrote.")
    given = json.loads(last["tool_calls"][0]["function"]["arguments"])
    assert given == right.steps[place].action.arguments
    assert "a reviewer stopped this step" in demo.messages[-2]["content"]
    assert "Z-000" in json.dumps(demo.messages[-3]) and "ACME" in demo.messages[0]["content"]


def test_what_the_model_reads_besides_the_text_counts_too() -> None:
    said = {"role": "user", "content": "hi"}
    for more in ({"name": "ann"}, {"reasoning": "hm"}):
        assert asked_of([said | more], []) != asked_of([said], [])


@pytest.mark.parametrize("prints", [False, True])
def test_a_template_that_prints_the_names_of_calls_is_noticed(prints: bool) -> None:
    from autonode_core.models.template import prints_call_names

    class Tokenizer:
        def apply_chat_template(self, messages: Any, **_: Any) -> str:
            return " ".join(
                f"{m['content']} {m.get('tool_call_id') if prints else ''}" for m in messages
            )

    assert prints_call_names(Tokenizer()) is prints


# Live work, as the customer runs it


class _Model(ChatHTTP):
    def __init__(self, engine: Any) -> None:
        super().__init__(("127.0.0.1", 0))
        self.engine = engine

    def answer(self, messages: Any, tools: Any, headers: Any) -> Generation:
        said = self.engine.generate(messages, tools, SEVERAL)
        ids = tuple(
            Tokens()(RENDER(template_messages(messages), template_tools(tools) or [], True))
        )
        return Generation(*list(vars(said).values())[:6], ids, (1, 2))


def lived(
    ledger: Ledger,
    policy: AccessPolicy,
    place: Path,
    engine: Any,
    version: str = "acme-helper-1",
    fields: Sequence[str] = ("harness", "messages", "tools"),
    hands_over: bool = False,
    runs: str = "acme-helper-1",
    differs: Any = None,
) -> tuple[Lived, list[Any]]:
    """One request, worked on by the same agent in the customer's own application."""
    import dataclasses

    case = CASES[0]
    more = {f"event.model_request.{name}": KEEP for name in fields}
    more |= {
        f"event.model_response.{n}": KEEP for n in ("tool_calls", "token_ids", "prompt_token_ids")
    }
    policy = policy.model_copy(update={"grants": {**policy.grants, **more}})
    roles = {i.role.value: ledger.session(policy, i) for i in policy.identities}
    collector = Collector(place / "spool", lambda: roles["reader"], retry_seconds=0.05)
    capture = Capture(collector, policy, Provenance(source="simulator", producer="desk"))
    observer = Observer(capture, harness=version)
    state = json.loads(json.dumps(case.initial_state))
    about = START, START + timedelta(hours=1)
    task = observer.task(SPEC, case.case_id, case.inputs, *about)
    attempt = task.attempt()

    def use(name: str, arguments: dict[str, Any]) -> str:
        try:
            return json.dumps(
                attempt.tool(name, arguments, lambda: SIMULATOR.call(state, name, arguments))
            )
        except ToolFailure as problem:
            return f"error: {problem}"

    from autonode_core.models import tool_definitions

    with (
        running(_Model(engine)) as inside,
        running(Gateway(("127.0.0.1", 0), inside, capture)) as url,
    ):
        through_agents_sdk(
            request_of(case.inputs),
            f"{url}/v1",
            tool_definitions(SPEC.public_view()),
            use,
            attempt.model_headers,
            hands_over,
        )
    attempt.end("finished")
    assert collector.settle(20), collector.counts
    collector.close(1)
    source = Provenance(source="simulator", producer="desk")
    base: dict[str, Any] = {
        "scope_id": SPEC.scope_id,
        "provenance": source,
        "task_id": task.task_id,
    }
    roles["evaluator"].append(
        PrivateEvidence(**base, values={BEFORE: case.initial_state, AFTER: state})
    )
    roles["reader"].append(Outcome(**base, success=True, observed_at=START + timedelta(minutes=5)))
    from autonode_testbench.full_cycle import OBSERVATION

    workflow = dataclasses.replace(WORK, harness=AgentsSDK(runs, hands_over=hands_over))
    sessions = roles["reader"], roles["evaluator"], roles["curator"]
    [one] = relive(*sessions, workflow, OBSERVATION, differs=differs)
    return one, roles["reader"].events(task.task_id)


def test_live_work_by_the_customers_agent_is_learned_word_for_word(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    one, events = lived(ledger, policy, tmp_path, two_lookups(CASES[0]))
    assert one.skipped is None and one.worked is not None
    requests = [e.payload for e in events if e.kind == "model_request"]
    replies = [e.payload for e in events if e.kind == "model_response"]
    _, asked = reproduce_with(AgentsSDK(), SPEC, SIMULATOR, one.worked.case, one.worked.answer)
    assert len(asked) == len(requests) == len(replies)
    for demo, sent, got in zip(as_asked(asked, ""), requests, replies, strict=True):
        # What training shows is what the server read, to the last token.
        [(shown, _), _] = segments(demo, RENDER, END)
        assert Tokens()(shown) == got["prompt_token_ids"]
        assert sent["harness"] == "acme-helper-1"
    assert [s.action.at_once for s in one.worked.answer.steps][:2] == [False, True]


def test_live_work_that_was_handed_over_is_learned_too(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    one, _ = lived(ledger, policy, tmp_path, handing_over(CASES[0]), hands_over=True)
    assert one.worked is not None, one.skipped
    agent = AgentsSDK(hands_over=True)
    _, asked = reproduce_with(agent, SPEC, SIMULATOR, one.worked.case, one.worked.answer)
    assert len({a.messages[0]["content"] for a in asked}) == 2


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"version": "acme-helper-2"}, OTHER_AGENT),
        ({"fields": ("harness",)}, UNSEEN),
    ],
)
def test_nothing_is_learned_from_an_agent_that_is_not_fully_known(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path, changes: dict[str, Any], why: str
) -> None:
    engine = Scripted(*as_said(by_expert(CASES[0])))
    one, _ = lived(ledger, policy, tmp_path, engine, **changes)
    assert one.worked is None and one.skipped == why


# In a process of its own, with the tools behind OpenEnv

CLIENT = """
import json, os, sys, urllib.request
from openenv.core.env_server import CallToolAction
from openenv import GenericEnvClient

given = json.load(sys.stdin)
with GenericEnvClient(base_url=os.environ["OPENENV_BASE_URL"]).sync() as tools:
    first = tools.reset()
    assert first.observation["inputs"] == given["inputs"]
    listed = tools.step({"type": "list_tools"}).observation["tools"]
    talk = [{"role": "user", "content": json.dumps(given["inputs"])}]
    offered = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                "parameters": t["input_schema"]}} for t in listed]
    while True:
        body = json.dumps({"model": "m", "messages": talk, "tools": offered}).encode()
        url = os.environ["OPENAI_BASE_URL"] + "/chat/completions"
        said = json.load(urllib.request.urlopen(urllib.request.Request(url, body)))
        message = said["choices"][0]["message"]
        talk.append(message)
        if not message.get("tool_calls"):
            break
        for call in message["tool_calls"]:
            function = call["function"]
            seen = tools.step({"type": "call_tool", "tool_name": function["name"],
                               "arguments": json.loads(function["arguments"])})
            assert seen.reward is None
            talk.append({"role": "tool", "tool_call_id": call["id"],
                         "content": json.dumps(seen.observation)})
print(message["content"])
"""


def test_an_agent_in_its_own_process_uses_the_simulator_through_openenv(tmp_path: Path) -> None:
    pytest.importorskip("openenv")
    script = tmp_path / "agent.py"
    script.write_text(CLIENT)
    agent = Process("acme-box-1", (sys.executable, str(script)), seconds=60)
    case = CASES[0]
    result, asked = reproduce_with(agent, SPEC, SIMULATOR, case, by_expert(case))
    assert result.receipt.final_state == case.expected_state
    assert len(asked) == len(result.receipt.steps) + 1

    wrong = Process("acme-box-1", (sys.executable, "-c", "import sys; sys.exit('no key')"))
    done, _ = run_harness(SPEC, SIMULATOR, case, wrong, Scripted(), SEVERAL)
    assert done.status is AttemptStatus.AGENT_ERROR and "no key" in str(done.error)


def test_a_step_can_be_stopped_without_the_systems_noticing() -> None:
    case, right = CASES[0], by_expert(CASES[0])
    steps = [step.action for step in right.steps]
    stopped = ToolResult(status=ToolStatus.BLOCKED, result="no")
    done, asked = lead(AgentsSDK(), SPEC, SIMULATOR, case, steps, "ok", instead=(1, stopped))
    assert len(done.receipt.steps) == len(steps) - 1
    assert asked[1].messages[-1]["content"] == "blocked: no"


def test_live_work_that_was_shown_otherwise_is_not_learned(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path
) -> None:
    engine = Scripted(*as_said(by_expert(CASES[0])))
    one, _ = lived(ledger, policy, tmp_path, engine, differs=lambda *_: "one token more")
    assert one.worked is None and one.skipped == f"{OTHERWISE}: one token more"


def test_what_the_server_read_is_compared_with_training(
    ledger: Ledger, policy: AccessPolicy, tmp_path: Path, make: Any, monkeypatch: Any
) -> None:
    def shown(messages: Any, tools: Any) -> list[int]:
        text = RENDER(template_messages(messages), template_tools(tools) or [], True)
        return list(Tokens()(text))

    desk = make()
    monkeypatch.setattr(desk.platform, "shown", lambda model: shown)
    engine = Scripted(*as_said(by_expert(CASES[0])))
    one, events = lived(ledger, policy, tmp_path, engine, differs=desk._differs)
    assert one.worked is not None and one.unread == 0
    [asked, *_] = [e.payload for e in events if e.kind == "model_request"]
    [said, *_] = [e.payload for e in events if e.kind == "model_response"]
    told = desk._differs("t", asked, {**said, "prompt_token_ids": [9, 9, 9]})
    assert "3 tokens were served" in told
    # Without tokens only its settings can tell.
    quiet = {"prompt_token_ids": None}
    assert desk._differs("t", asked, quiet) is None
    odd = {"sampling": {"chat_template_kwargs": {"enable_thinking": True}}}
    assert "chat_template_kwargs" in desk._differs("t", {**asked, **odd}, quiet)
    picture = {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}
    assert "training cannot show it" in desk._differs("t", {**asked, **picture}, said)


def test_a_model_that_reads_something_else_than_in_training_is_not_used() -> None:
    def shown(messages: Any, tools: Any) -> list[int]:
        return list(Tokens()(RENDER(template_messages(messages), tools, True)))

    messages = [{"role": "user", "content": "hi"}]
    ours = tuple(shown(messages, []))

    class Server:
        read: tuple[int, ...] | None = ours

        def generate(self, *_: Any) -> Generation:
            return Generation("yes", (), "stop", 1, 1, 1.0, self.read, (1,))

    server = Server()
    exact = Exact(server, shown)
    assert exact.generate(messages, [], SEVERAL).text == "yes"
    for read, why in ((ours[:-1], "apart from token"), (None, "did not tell")):
        server.read = read
        with pytest.raises(ContractError, match=f"not_exact.*{why}"):
            exact.generate(messages, [], SEVERAL)
