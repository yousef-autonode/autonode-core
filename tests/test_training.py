import json
import re
from collections.abc import Hashable
from pathlib import Path
from typing import Any

import jinja2
import pytest
from bench import capture, store_outcome, succeeded
from conftest import PROVENANCE

from autonode_core.contracts import Split
from autonode_core.data import Row, RowStore, SplitPlan, build_datasets
from autonode_core.environments import run_attempt
from autonode_core.errors import ContractError
from autonode_core.models import Decoding, Generation, ModelAgent, ModelManifest, file_digest
from autonode_core.store import Session
from autonode_core.training import IGNORED, demonstration, encode, segments
from autonode_core.training.demonstrations import template_messages
from autonode_testbench.helpdesk import (
    HelpdeskSimulator,
    careful_agent,
    generate_cases,
    task_spec,
)

SPEC = task_spec()
TEMPLATE = Path(__file__).parent / "data" / "qwen3.5-chat-template.jinja"
END = "<|im_end|>"


def compile_template(text: str) -> Any:
    environment = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)

    def fail(message: str) -> None:
        raise ValueError(message)

    environment.globals["raise_exception"] = fail
    template = environment.from_string(text)

    def render(messages: Any, tools: Any, start_reply: bool) -> str:
        return template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=start_reply,
            enable_thinking=False,
        )

    return render


RENDER = compile_template(TEMPLATE.read_text())


class Tokens:
    """Enough of a tokenizer to test masks: special marks, words and single characters."""

    def __init__(self) -> None:
        self.known: dict[str, int] = {}

    def __call__(self, text: str) -> list[int]:
        parts = re.findall(r"<\|?[^<>]*\|?>|\w+|\s+|.", text)
        assert "".join(parts) == text
        return [self.known.setdefault(part, len(self.known)) for part in parts]

    def text(self, ids: list[int]) -> str:
        names = {number: part for part, number in self.known.items()}
        return "".join(names[i] for i in ids)


@pytest.fixture
def rows(reader: Session, curator: Session, tmp_path: Path) -> list[Row]:
    links: dict[str, set[Hashable]] = {}
    for case in generate_cases(1, 60):
        task, result, _ = capture(reader, case, careful_agent)
        store_outcome(reader, task, succeeded(result))
        links[task.record_id] = {case.family}
    store = RowStore(tmp_path)
    plan = SplitPlan(salt="s", shares={Split.TRAIN: 1.0})
    built = build_datasets(curator, store, list(links), links, ["message"], plan, PROVENANCE)
    return store.load(curator, built.datasets[Split.TRAIN].record_id)


def test_the_template_is_the_pinned_models_own() -> None:
    manifest = ModelManifest.model_validate_json(
        (Path(__file__).parent.parent / "models" / "qwen3.5-4b.json").read_text()
    )
    assert file_digest(TEMPLATE) == manifest.files["chat_template.jinja"]


def test_a_demonstration_is_exactly_what_the_model_sees_when_serving() -> None:
    """Drives the real agent and compares each prompt with the training text at that point."""
    prompts: list[str] = []
    case = next(c for c in generate_cases(1, 60) if "order_timeout" in c.slices)

    class Recording:
        def generate(self, messages: Any, tools: Any, decoding: Decoding) -> Generation:
            prompts.append(RENDER(template_messages(messages), tools, True))
            step = steps.pop(0) if steps else None
            if step is None:
                return Generation(final, (), "stop", 1, 1, 1)
            calls = ((step.action.tool, json.dumps(step.action.arguments)),)
            return Generation("", calls, "tool_calls", 1, 1, 1)

    receipt = run_attempt(SPEC, HelpdeskSimulator(), case, careful_agent).receipt
    steps, final = list(receipt.steps), str(receipt.final_message)
    run_attempt(SPEC, HelpdeskSimulator(), case, ModelAgent(Recording(), Decoding()))

    pieces = segments(demonstration(SPEC, row_of(case, receipt)), RENDER, END)
    shown = ""
    trained_from = []
    for text, trained in pieces:
        if trained:
            trained_from.append(shown)
        shown += text
    assert trained_from == prompts


def row_of(case: Any, receipt: Any) -> Row:
    steps: list[Any] = []
    for step in receipt.steps:
        call = {"tool_name": step.action.tool, "tool_args": step.action.arguments}
        steps.append({"kind": "tool_call", **call})
        steps.append({"kind": "tool_result", **step.result.model_dump(mode="json")})
    steps += [{"kind": "model_response", "text": receipt.final_message}, {"kind": "attempt_end"}]
    fields = {"inputs": case.inputs, "steps": steps, "success": True}
    return Row(row_id="r", family="f", task_id="t", outcome_id="o", event_ids=(), fields=fields)


def test_only_the_models_own_words_are_trained(rows: list[Row]) -> None:
    for row in rows:
        tokens = Tokens()
        demo = demonstration(SPEC, row)
        encoded = encode(segments(demo, RENDER, END), tokens, 10_000)
        assert len(encoded.input_ids) == len(encoded.labels)
        trained = tokens.text([t for t in encoded.labels if t != IGNORED])
        replies = trained.split(END)
        assert replies.pop() == ""
        assert len(replies) == sum(m["role"] == "assistant" for m in demo.messages)
        for reply in replies[:-1]:
            assert reply.startswith("<tool_call>") and reply.endswith("</tool_call>")
        assert replies[-1].startswith("The request is closed as")
        for unseen in ("tool_response", "<|im_start|>", "People may change", "<think>", '"phone":'):
            assert unseen not in trained


def test_a_template_that_rewrites_history_is_refused(rows: list[Row]) -> None:
    def shrinking(messages: Any, tools: Any, start_reply: bool) -> str:
        return f"{len(messages)} messages\n" + RENDER(messages, tools, start_reply)

    with pytest.raises(ContractError) as caught:
        segments(demonstration(SPEC, rows[0]), shrinking, END)
    assert caught.value.code == "template_mismatch"


def test_an_example_is_refused_rather_than_cut(rows: list[Row]) -> None:
    pieces = segments(demonstration(SPEC, rows[0]), RENDER, END)
    size = len(encode(pieces, Tokens(), 10_000).input_ids)
    encode(pieces, Tokens(), size)
    with pytest.raises(ContractError) as caught:
        encode(pieces, Tokens(), size - 1)
    assert caught.value.code == "too_long"


def test_pieces_that_tokenize_differently_together_are_refused() -> None:
    with pytest.raises(ContractError) as caught:
        encode([("one", False), ("two", True)], Tokens(), 100)
    assert caught.value.code == "token_boundary"


def test_a_failed_attempt_is_never_a_demonstration(rows: list[Row]) -> None:
    failed = rows[0].model_copy(update={"fields": {**rows[0].fields, "success": False}})
    with pytest.raises(ContractError):
        demonstration(SPEC, failed)
