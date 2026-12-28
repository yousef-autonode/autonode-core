"""From examples to a serving model on an ordinary computer, with the same code as on GPUs."""

import json
from pathlib import Path

import pytest

from autonode_core.errors import ContractError
from autonode_core.evaluation import grade_all
from autonode_core.models import Decoding, run_cases
from autonode_core.models.local import read_calls
from autonode_core.training import (
    TokenDistillationJob,
    TrainingJob,
    decisions,
    distill_tokens,
    encode_all,
    export,
    renderer,
    train,
    vocabulary_problems,
)
from autonode_testbench.helpdesk import HELPDESK, generate_cases
from autonode_testbench.practice import make_demonstrations

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "order",
            "parameters": {
                "properties": {"item": {"type": "string"}, "count": {"type": "integer"}}
            },
        },
    }
]


def test_a_reply_is_split_into_text_and_calls() -> None:
    call = (
        "<tool_call>\n<function=order>\n<parameter=item>\nblue\npen\n</parameter>\n"
        "<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>"
    )
    text, [(name, arguments)] = read_calls(f"I will order.\n{call}", TOOLS)
    assert (text, name) == ("I will order.", "order")
    assert json.loads(arguments) == {"item": "blue\npen", "count": 3}
    # What isn't a number stays as written, for the workflow's own check to refuse.
    _, [(_, arguments)] = read_calls(call.replace("\n3\n", "\nmany\n"), TOOLS)
    assert json.loads(arguments)["count"] == "many"
    assert read_calls("No call <tool_call> here", TOOLS) == ("No call <tool_call> here", ())
    assert len(read_calls(call + call, TOOLS)[1]) == 2


def test_a_small_model_learns_and_works_without_a_gpu(ledger, policy, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("trl")
    from autonode_core.models.local import LocalEngine
    from autonode_testbench.tiny import make_tiny_model

    cases = generate_cases(1, 1)
    demos = make_demonstrations(ledger, policy, tmp_path / "rows", 0, cases=cases).demonstrations
    base = tmp_path / "base"
    manifest = make_tiny_model(base, [json.dumps(vars(d)) for d in demos])
    job = TrainingJob(
        base=manifest.digest(),
        dataset_id="local",
        epochs=180,
        batch_size=1,
        learning_rate=5e-3,
        lora_rank=32,
        lora_alpha=64,
        save_every=1000,
    )
    examples = encode_all(base, demos, job.max_tokens)
    train(job, manifest, base, examples, tmp_path / "run", stop_after=20)
    metrics = train(job, manifest, base, examples, tmp_path / "run")
    assert metrics["resumed_from"] is not None
    trained = export(manifest, base, tmp_path / "run/adapter", tmp_path / "new")

    def solved(folder: Path, which) -> int:  # type: ignore[no-untyped-def]
        engine = LocalEngine(folder, which)
        decoding = Decoding(max_tokens=300)
        run = run_cases(HELPDESK.spec(), HELPDESK.simulator(), cases, engine, decoding, parallel=1)
        return sum(s.success for s in grade_all(HELPDESK.grader(), run.receipts))

    assert solved(base, manifest) == 0
    assert solved(tmp_path / "new", trained) == len(cases)

    # The trained model now teaches an untrained one, word by word.
    from transformers import AutoTokenizer

    render = renderer(AutoTokenizer.from_pretrained(base))
    points = [point for demo in demos for point in decisions(demo, None, render)]
    lesson = TokenDistillationJob(
        base=manifest.digest(),
        teacher=trained.digest(),
        dataset_id="local",
        epochs=40,
        batch_size=len(points),
        learning_rate=5e-3,
        max_reply_tokens=40,
        beta=0,
        warmup_steps=2,
    )
    pair = (manifest, base), (trained, tmp_path / "new")
    learned = distill_tokens(lesson, *pair, points, tmp_path / "taught")
    losses = list(learned["losses"].values())
    print(losses)
    assert sum(losses[-5:]) < 0.5 * sum(losses[:5])
    with pytest.raises(ContractError, match="wrong_base"):
        distill_tokens(lesson, pair[1], pair[0], points, tmp_path / "taught")


def test_models_with_other_words_cannot_be_compared_word_by_word() -> None:
    ours = {"a": 0, "b": 1, "<call>": 2}
    assert vocabulary_problems(ours, ours, [([0, 1], [0, 1])]) == []
    # A number that differs but is never used does no harm.
    assert vocabulary_problems(ours, {**ours, "<call>": 3, "<x>": 2}, [([0], [0])]) == []
    found = vocabulary_problems(ours, {"a": 0, "b": 1, "<x>": 2}, [([0, 2], [0, 2])])
    assert found == ["1 numbers stand for different words, such as 2"]
    assert "split" in vocabulary_problems(ours, ours, [([0], [1, 0])])[0]
