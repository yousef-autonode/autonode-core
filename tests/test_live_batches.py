"""What people see as the lesson of a step is exactly what the trainer learns from in it."""

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("trl")

from autonode_core import live
from autonode_core.contracts import Method
from autonode_core.models.template import load_tokenizer
from autonode_core.training import JOBS, Lesson, encode_all, teach, train
from autonode_core.training.shown import examples
from autonode_testbench.helpdesk import HELPDESK, generate_cases
from autonode_testbench.practice import make_demonstrations, notes_for
from autonode_testbench.tiny import make_tiny_model


class Kept(live.Sheet):
    """Keeps every lesson, not only the latest."""

    all: list[tuple[int, str, Any]]

    def lesson(self, step: int, sort: str, items: Any) -> None:
        self.all.append((step, sort, json.loads(json.dumps(items))))


@pytest.fixture
def told(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    sheet = Kept(live.Folder(tmp_path / "live"), "job", "train")
    sheet.all = []
    monkeypatch.setattr("autonode_core.live.sheet._job", sheet)
    yield sheet
    sheet.close()


def learned_from(monkeypatch: pytest.MonkeyPatch, trainer: Any) -> list[Any]:
    """What reaches the model in each step."""
    seen: list[Any] = []
    step = trainer.training_step

    def watched(self: Any, model: Any, inputs: Any, *more: Any) -> Any:
        seen.append(inputs)
        return step(self, model, inputs, *more)

    monkeypatch.setattr(trainer, "training_step", watched)
    return seen


def test_the_shown_batch_is_the_one_trained_also_after_a_crash(
    ledger: Any, policy: Any, tmp_path: Path, told: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trl import SFTTrainer

    cases = generate_cases(1, 7)
    demos = make_demonstrations(ledger, policy, tmp_path / "rows", 0, cases=cases).demonstrations
    manifest = make_tiny_model(tmp_path / "base", [json.dumps(vars(d)) for d in demos])
    encoded = encode_all(tmp_path / "base", manifest, demos, 8192)
    about = {"base": manifest.digest(), "dataset_id": "local", "epochs": 3, "batch_size": 2}
    job = JOBS[Method.SFT](**about, warmup_steps=0, save_every=1000)
    seen, rows = learned_from(monkeypatch, SFTTrainer), examples(demos)
    place = tmp_path / "run"
    # It stops in the middle of the second time through.
    train(job, manifest, tmp_path / "base", encoded, place, stop_after=6, shown=rows)
    train(job, manifest, tmp_path / "base", encoded, place, shown=rows)

    assert [step for step, *_ in told.all] == list(range(1, 13)) and len(seen) == 12
    for (_, sort, items), inputs in zip(told.all, seen, strict=True):
        assert sort == "examples"
        trained = [
            [int(t) for t, on in zip(ids, mask, strict=True) if on]
            for ids, mask in zip(inputs["input_ids"], inputs["attention_mask"], strict=True)
        ]
        assert trained == [encoded[one["place"]].input_ids for one in items]
        assert all(one["asked"] == demos[one["place"]].opening for one in items)
    assert len({one["place"] for *_, items in told.all[:4] for one in items}) == len(demos)


@pytest.mark.parametrize("method", [Method.SELF_DISTILLATION, Method.TOKEN_DISTILLATION])
def test_methods_that_learn_reply_by_reply_show_the_right_requests(
    ledger: Any,
    policy: Any,
    tmp_path: Path,
    told: Any,
    monkeypatch: pytest.MonkeyPatch,
    method: Method,
) -> None:
    import trl
    from trl.experimental.sdft import SDFTTrainer

    cases = generate_cases(1, 3)
    demos = make_demonstrations(ledger, policy, tmp_path / "rows", 0, cases=cases).demonstrations
    notes = notes_for(cases)
    texts = [json.dumps(vars(d)) for d in demos] + list(notes.values())
    manifest = make_tiny_model(tmp_path / "base", texts)
    start = manifest, tmp_path / "base"
    kind = SDFTTrainer if method is Method.SELF_DISTILLATION else trl.DistillationTrainer
    seen = learned_from(monkeypatch, kind)
    more = {} if method is Method.SELF_DISTILLATION else {"teacher": manifest.digest()}
    job = JOBS[method](
        base=manifest.digest(),
        dataset_id="local",
        epochs=1,
        batch_size=2,
        warmup_steps=0,
        max_reply_tokens=12,
        **more,
    )
    work = HELPDESK.spec(), HELPDESK.simulator(), HELPDESK.reward()
    teach(method, job, Lesson(demos, notes), start, work, tmp_path / "out", teacher=start)
    assert told.all and len(told.all) == len(seen)
    tokenizer = load_tokenizer(tmp_path / "base", manifest)
    for (_, _, items), inputs in zip(told.all, seen, strict=True):
        if isinstance(inputs, list):
            prompts = [one["prompt"] for one in inputs]
        else:
            ids = inputs.get("prompt_ids", inputs.get("prompts", inputs.get("input_ids")))
            prompts = [tokenizer.decode(one) for one in ids]
        assert len(prompts) == len(items)
        for one, prompt in zip(items, prompts, strict=True):
            assert one["asked"] in prompt and one["taught"]


def test_practice_shows_every_attempt_at_every_task(
    ledger: Any, policy: Any, tmp_path: Path, told: Any
) -> None:
    cases = generate_cases(1, 3)
    demos = make_demonstrations(ledger, policy, tmp_path / "rows", 0, cases=cases).demonstrations
    manifest = make_tiny_model(tmp_path / "base", [json.dumps(vars(d)) for d in demos])
    method = Method.REINFORCEMENT
    job = JOBS[method](
        base=manifest.digest(),
        dataset_id="local",
        steps=2,
        attempts=2,
        cases_per_step=2,
        batch_size=4,
        max_reply_tokens=30,
        max_turns=2,
        warmup_steps=0,
    )
    work = HELPDESK.spec(), HELPDESK.simulator(), HELPDESK.reward()
    teach(method, job, Lesson(cases=cases), (manifest, tmp_path / "base"), work, tmp_path / "out")
    by_name = {case.case_id: case for case in cases}
    assert [(step, sort, len(items)) for step, sort, items in told.all] == [
        (1, "tasks", 2),
        (2, "tasks", 2),
    ]
    for _, _, items in told.all:
        for task in items:
            case = by_name[task["case"]]
            assert json.loads(task["asked"]) == case.inputs
            assert json.loads(task["right_end"]) == case.expected_state
            assert len(task["attempts"]) == 2
            assert {"did", "said", "right", "ended", "reward", "after"} <= set(task["attempts"][0])
    about = told._told["about"]
    assert about["environment"]["most_steps"] == 2 and about["environment"]["tools"]
    assert about["settings"]["attempts"] == 2 and about["method"] == "reinforcement"
