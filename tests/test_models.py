import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from autonode_core.cli import load_definition
from autonode_core.environments import Finish, Limits, ToolCall, ToolResult, View
from autonode_core.environments.runner import Step
from autonode_core.errors import AutoNodeError, ContractError
from autonode_core.evaluation import grade_all
from autonode_core.models import (
    AdapterManifest,
    ChatServer,
    Decoding,
    EngineError,
    Generation,
    ModelAgent,
    ModelManifest,
    file_digest,
    require_compatible,
    run_cases,
    success_by_slice,
)
from autonode_core.training.teacher import QUOTED
from autonode_testbench.helpdesk import (
    FinalStateGrader,
    HelpdeskSimulator,
    careful_agent,
    generate_cases,
    hasty_agent,
    task_spec,
)

MANIFEST = Path(__file__).parent.parent / "models" / "qwen3.5-4b.json"
SPEC, SIM, GRADER = task_spec(), HelpdeskSimulator(), FinalStateGrader()


def reply(text: str = "", *calls: tuple[str, str], reason: str = "stop") -> Generation:
    return Generation(text, calls, reason, prompt_tokens=10, completion_tokens=5, latency_ms=1)


class ScriptedModel:
    """Answers as a scripted agent would, working only from the messages a model is given."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.requests: list[Any] = []

    def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
        self.requests.append(json.loads(json.dumps([messages, tools])))
        # Notes from earlier work may stand below the request.
        request = messages[1]["content"].split(f"\n\n{QUOTED}")[0]
        # The only input of some work is a text of many lines.
        lines = [request] if request.startswith("packet: ") else request.split("\n")
        inputs = dict(line.split(": ", 1) for line in lines)
        history = []
        for asked, answered in zip(messages[2::2], messages[3::2], strict=True):
            call, result = asked["tool_calls"][0], json.loads(answered["content"])
            assert call["id"] == answered["tool_call_id"]
            function = call["function"]
            action = ToolCall(tool=function["name"], arguments=json.loads(function["arguments"]))
            history.append(Step(action=action, result=ToolResult.model_validate(result)))
        action = self.agent(View({}, inputs, tuple(history)))
        if isinstance(action, Finish):
            return reply(action.message)
        return reply("", (action.tool, json.dumps(action.arguments)))


class Always:
    def __init__(self, generation: Generation) -> None:
        self.generation = generation

    def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
        return self.generation


def test_a_model_gets_everything_it_needs_and_nothing_private() -> None:
    cases = generate_cases(5, 80)
    model = ScriptedModel(careful_agent)
    run = run_cases(SPEC, SIM, cases, model, Decoding(), parallel=8)
    assert [r.case_id for r in run.receipts] == [c.case_id for c in cases]
    assert all(s.success and not s.invalid for s in grade_all(GRADER, run.receipts))
    assert run.completion_tokens == 5 * len(run.latencies_ms) == 5 * len(model.requests)
    sent = json.dumps(model.requests)
    for private in ("expected_state", "faults", "grader_ref", "outcome_source", "slices"):
        assert private not in sent


def test_results_are_counted_by_slice() -> None:
    run = run_cases(SPEC, SIM, generate_cases(5, 80), ScriptedModel(hasty_agent), Decoding())
    counts = success_by_slice(grade_all(GRADER, run.receipts))
    assert counts["all"][1] == 80
    assert counts["update"][0] == counts["update"][1]
    assert counts["order_timeout"][0] < counts["order_timeout"][1]


@pytest.mark.parametrize("raw", ["{not json", "[1]"])
def test_an_unreadable_call_is_recorded_as_invalid(raw: str) -> None:
    model = Always(reply("", ("close_request", raw), reason="length"))
    run = run_cases(SPEC, SIM, generate_cases(5, 1), model, Decoding(), Limits(max_steps=2))
    (score,) = grade_all(GRADER, run.receipts)
    assert score.invalid and not score.success
    assert run.receipts[0].steps[0].action.arguments == {"text": raw}
    assert run.truncated == 2


def test_a_server_failure_stops_the_run_instead_of_lowering_the_score() -> None:
    class Down:
        def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
            raise EngineError("engine_unavailable", "connection refused")

    with pytest.raises(ContractError) as caught:
        run_cases(SPEC, SIM, generate_cases(5, 40), Down(), Decoding())
    assert caught.value.code == "attempt_failed"


def test_an_agent_cannot_carry_one_attempt_into_another() -> None:
    case = generate_cases(5, 1)[0]
    agent = ModelAgent(Always(reply("done")), Decoding())
    view = View(SPEC.public_view(), dict(case.inputs), ())
    agent(view)
    with pytest.raises(RuntimeError):
        agent(view)


@pytest.fixture
def server() -> Iterator[HTTPServer]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            self.server.received = json.loads(self.rfile.read(length))  # type: ignore
            status, body = self.server.answer  # type: ignore
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    running = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield running
    running.shutdown()
    running.server_close()


def ask(server: HTTPServer) -> Generation:
    engine = ChatServer(f"http://127.0.0.1:{server.server_port}/", "base", (7,), 5)
    return engine.generate([{"role": "user", "content": "hi"}], [], Decoding(max_tokens=9))


def test_a_chat_server_reply_is_read(server: HTTPServer) -> None:
    call = {"id": "x", "type": "function", "function": {"name": "t", "arguments": "{}"}}
    answer = {
        "choices": [
            {"message": {"content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4},
    }
    server.answer = (200, json.dumps(answer).encode())  # type: ignore
    result = ask(server)
    assert (result.text, result.calls, result.prompt_tokens) == ("", (("t", "{}"),), 3)
    received = server.received  # type: ignore
    assert received["stop_token_ids"] == [7] and received["temperature"] == 0
    assert received["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        ((500, b"out of memory"), "engine_refused"),
        ((200, b"<html>"), "engine_reply_invalid"),
        ((200, b'{"choices": []}'), "engine_reply_invalid"),
    ],
)
def test_a_bad_reply_is_an_engine_error(
    server: HTTPServer, answer: tuple[int, bytes], code: str
) -> None:
    server.answer = answer  # type: ignore
    with pytest.raises(EngineError) as caught:
        ask(server)
    assert caught.value.code == code


def test_a_manifest_needs_a_fixed_revision() -> None:
    manifest = load_definition(ModelManifest, MANIFEST)
    with pytest.raises(ValueError):
        ModelManifest.model_validate({**manifest.model_dump(), "revision": "main"})


def test_altered_or_missing_model_files_are_refused(tmp_path: Path) -> None:
    weights = tmp_path / "weights"
    weights.write_bytes(b"right")
    base = load_definition(ModelManifest, MANIFEST)
    manifest = base.model_copy(update={"files": {"weights": file_digest(weights)}})
    manifest.verify_files(tmp_path)
    weights.write_bytes(b"wrong")
    with pytest.raises(AutoNodeError, match="weights"):
        manifest.verify_files(tmp_path)
    weights.unlink()
    with pytest.raises(AutoNodeError, match="weights"):
        manifest.verify_files(tmp_path)


def test_an_adapter_only_fits_the_base_it_was_trained_on() -> None:
    base = load_definition(ModelManifest, MANIFEST)
    adapter = AdapterManifest(
        adapter_id="a1", scope_id="demo", base_digest=base.digest(), files=base.files
    )
    require_compatible(base, adapter)
    with pytest.raises(ContractError) as caught:
        require_compatible(base.model_copy(update={"revision": "0" * 40}), adapter)
    assert caught.value.code == "incompatible_adapter"
