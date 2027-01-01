"""From examples to a serving model on an ordinary computer, with the same code as on GPUs."""

import json
import shutil
from pathlib import Path
from typing import Any

import memos
import pytest

from autonode_core.contracts import Method
from autonode_core.errors import ContractError
from autonode_core.evaluation import grade_all
from autonode_core.models import Decoding, ModelManifest, opening_messages, run_cases
from autonode_core.models.template import TOOL_FORMATS
from autonode_core.progress import Progress, WillNotFinish, watching
from autonode_core.training import (
    JOBS,
    Demonstration,
    Lesson,
    LocalWorker,
    PreferenceJob,
    ReinforcementJob,
    TokenDistillationJob,
    TrainingJob,
    decisions,
    distill_tokens,
    encode_all,
    explained,
    export,
    prefer,
    reinforce,
    renderer,
    teach,
    train,
    vocabulary_problems,
)
from autonode_testbench.helpdesk import HELPDESK, generate_cases
from autonode_testbench.practice import make_demonstrations

read_calls = TOOL_FORMATS["qwen3_coder"]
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


def test_a_call_written_as_json_is_read_too() -> None:
    read = TOOL_FORMATS["hermes"]
    call = '<tool_call>\n{"name": "order", "arguments": {"item": "pen", "count": 3}}\n</tool_call>'
    assert read(f"I will.\n{call}", TOOLS) == (
        "I will.",
        (("order", '{"item": "pen", "count": 3}'),),
    )
    # With one that nobody can read, none counts.
    broken = call + "<tool_call>{oh}</tool_call>"
    assert read(broken, TOOLS) == (broken, ())


def test_a_small_model_learns_and_works_without_a_gpu(ledger, policy, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("trl")
    from autonode_core.models.local import LocalEngine
    from autonode_testbench.tiny import make_tiny_model

    cases = generate_cases(1, 1)
    demos = make_demonstrations(ledger, policy, tmp_path / "rows", 0, cases=cases).demonstrations
    base = tmp_path / "base"
    manifest = make_tiny_model(base, [json.dumps(vars(d)) for d in demos])
    examples = encode_all(base, manifest, demos, 8192)

    def solved(folder: Path, which: ModelManifest) -> int:
        engine = LocalEngine(folder, which)
        decoding = Decoding(max_tokens=300)
        run = run_cases(HELPDESK.spec(), HELPDESK.simulator(), cases, engine, decoding, parallel=1)
        return sum(s.success for s in grade_all(HELPDESK.grader(), run.receipts))

    def learn(seed: int) -> ModelManifest:
        job = TrainingJob(
            base=manifest.digest(),
            dataset_id="local",
            epochs=180,
            batch_size=1,
            learning_rate=5e-3,
            lora_rank=32,
            lora_alpha=64,
            save_every=1000,
            seed=seed,
        )
        run = tmp_path / f"run-{seed}"
        train(job, manifest, base, examples, run, stop_after=20)
        assert train(job, manifest, base, examples, run)["resumed_from"] is not None
        shutil.rmtree(tmp_path / "new", ignore_errors=True)
        return export(manifest, base, run / "adapter", tmp_path / "new")

    # Training that cannot fit stops after a few steps, not when its time is up.
    hopeless = Progress(1, trial_seconds=0)
    long = TrainingJob(base=manifest.digest(), dataset_id="local", epochs=10**6, batch_size=1)
    with watching(hopeless), pytest.raises(WillNotFinish):
        train(long, manifest, base, examples, tmp_path / "hopeless")

    assert solved(base, manifest) == 0
    # On some processors a model this small gets stuck on a single word. Another start helps.
    for seed in range(3):
        trained = learn(seed)
        if solved(tmp_path / "new", trained) == len(cases):
            break
    else:
        pytest.fail("the small model learned nothing")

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
    assert sum(losses[-5:]) < 0.5 * sum(losses[:5])
    with pytest.raises(ContractError, match="wrong_base"):
        distill_tokens(lesson, pair[1], pair[0], points, tmp_path / "taught")

    # It also practises, with the attempts made by two workers that only get its adapter.
    practice = ReinforcementJob(
        base=trained.digest(),
        dataset_id="local",
        steps=4,
        attempts=4,
        cases_per_step=1,
        batch_size=4,
        max_reply_tokens=160,
        max_turns=5,
        warmup_steps=0,
        save_every=1000,
        max_lag=1,
    )
    helpers = [LocalWorker(tmp_path / "new", trained, 160) for _ in range(2)]

    def practise(stop_after: int | None = None) -> dict[str, Any]:
        about = HELPDESK.spec(), HELPDESK.simulator(), HELPDESK.reward(), cases
        place = tmp_path / "practice"
        return reinforce(
            practice,
            trained,
            tmp_path / "new",
            *about,
            place,
            workers=helpers,
            stop_after=stop_after,
        )

    first = practise(stop_after=2)
    assert first["steps"] == 2 and first["workers"]["published"] == 1
    then = practise()
    assert then["resumed_from"] is not None and then["steps"] == 4 and len(then["watch"]) == 4
    assert then["practice"]["groups"] == 4 and then["practice"]["attempts"] == 16
    assert then["workers"]["failures"] == 0 and then["workers"]["difference"][0] < 0.01
    assert any(step["success"] for step in then["watch"])


def test_models_with_other_words_cannot_be_compared_word_by_word() -> None:
    ours = {"a": 0, "b": 1, "<call>": 2}
    assert vocabulary_problems(ours, ours, [([0, 1], [0, 1])]) == []
    # A number that differs but is never used does no harm.
    assert vocabulary_problems(ours, {**ours, "<call>": 3, "<x>": 2}, [([0], [0])]) == []
    found = vocabulary_problems(ours, {"a": 0, "b": 1, "<x>": 2}, [([0, 2], [0, 2])])
    assert found == ["1 numbers stand for different words, such as 2"]
    assert "split" in vocabulary_problems(ours, ours, [([0], [1, 0])])[0]


@pytest.mark.parametrize("which", ["make_tiny_model", "make_other_model"])
def test_every_method_trains_through_the_same_door(  # type: ignore[no-untyped-def]
    ledger, policy, tmp_path: Path, which: str
) -> None:
    pytest.importorskip("trl")
    from autonode_core.models.local import LocalEngine
    from autonode_testbench import tiny
    from autonode_testbench.practice import notes_for, worked_by_expert

    cases = generate_cases(1, 2)
    demos = make_demonstrations(ledger, policy, tmp_path / "rows", 0, cases=cases).demonstrations
    notes = notes_for(cases)
    texts = [json.dumps(vars(d)) for d in demos] + list(notes.values())
    manifest = getattr(tiny, which)(tmp_path / "base", texts)
    start = manifest, tmp_path / "base"
    work = HELPDESK.spec(), HELPDESK.simulator(), HELPDESK.reward()
    spec, right = HELPDESK.spec(), worked_by_expert(HELPDESK, cases)
    mistakes = [
        demo
        for one in right
        for demo in explained(
            spec,
            one.case.inputs,
            ((), "No."),
            (one.answer.steps, one.answer.final_message),
            "Look first.",
            lambda tool: not tool.startswith("look"),
        )
    ]
    assert len(mistakes) == len(right)
    lessons = {
        Method.EXPLAINED_CORRECTION: Lesson(mistakes),
        Method.PREFERENCE: Lesson(demos, reads=["look_up_request", "look_up_record"], cases=cases),
        Method.TOKEN_DISTILLATION: Lesson(demos),
        Method.SFT: Lesson(demos),
        Method.DISTILLATION: Lesson(demos),
        Method.SELF_DISTILLATION: Lesson(demos, notes),
        Method.REINFORCEMENT: Lesson(cases=cases),
    }
    few: dict[Method, dict[str, Any]] = {Method.SELF_DISTILLATION: {"max_reply_tokens": 12}}
    few[Method.SFT] = few[Method.DISTILLATION] = {}
    few[Method.EXPLAINED_CORRECTION] = {}
    few[Method.PREFERENCE] = {"max_reply_tokens": 12, "samples": 2}
    few[Method.TOKEN_DISTILLATION] = {"max_reply_tokens": 12, "teacher": manifest.digest()}
    few[Method.REINFORCEMENT] = {
        "steps": 2,
        "attempts": 2,
        "cases_per_step": 1,
        "batch_size": 2,
        "max_reply_tokens": 30,
        "max_turns": 2,
    }
    for method, lesson in lessons.items():
        settings = {"batch_size": 2, "epochs": 1, "warmup_steps": 0, **few[method]}
        job = JOBS[method](base=manifest.digest(), dataset_id="local", **settings)
        # Exactly what a worker elsewhere would get.
        sent = Lesson.from_json(json.loads(json.dumps(lesson.to_json())))
        metrics, new = teach(method, job, sent, start, work, tmp_path / method, teacher=start)
        if method is Method.PREFERENCE:
            # Random weights never choose anything that could be carried out.
            assert metrics["nothing_to_learn"] and new == manifest
            continue
        assert metrics["steps"] > 0 and metrics["seconds"] > 0
        assert new.derived_from == manifest.digest()
        # Attempts by random weights all fail alike, so there practice has nothing to learn from.
        assert new.files != manifest.files or method in (
            Method.REINFORCEMENT,
            Method.TOKEN_DISTILLATION,  # from itself
        )
        engine = LocalEngine(tmp_path / method / "model", new)
        assert engine.generate([{"role": "user", "content": "x"}], [], Decoding(max_tokens=2))
        with pytest.raises(ContractError, match="empty_lesson"):
            teach(method, job, Lesson(), start, work, tmp_path / "none")
    # The result of one is where the next goes on, as in a sequence of methods.
    trained = tmp_path / Method.SFT
    then = ModelManifest.model_validate_json((trained / "manifest.json").read_text())
    job = JOBS[Method.DISTILLATION](base=then.digest(), dataset_id="local", warmup_steps=0)
    _, last = teach(
        Method.DISTILLATION, job, Lesson(demos), (then, trained / "model"), work, tmp_path / "two"
    )
    assert last.derived_from == then.digest()


def test_preference_moves_a_model_toward_the_expert(  # type: ignore[no-untyped-def]
    ledger, policy, tmp_path: Path
) -> None:
    pytest.importorskip("trl")
    from transformers import AutoTokenizer

    from autonode_testbench.tiny import make_tiny_model

    cases = generate_cases(1, 1)
    demos = make_demonstrations(ledger, policy, tmp_path / "rows", 0, cases=cases).demonstrations
    manifest = make_tiny_model(tmp_path / "base", [json.dumps(vars(d)) for d in demos])
    tokenizer = AutoTokenizer.from_pretrained(tmp_path / "base")
    said = tokenizer.encode("I did nothing." + tokenizer.eos_token, add_special_tokens=False)

    class Idle:
        def sample(self, step: int, prompts: Any, seed: int) -> Any:
            return [(said, [0.0] * len(said)) for _ in prompts]

    job = PreferenceJob(
        base=manifest.digest(),
        dataset_id="local",
        epochs=8,
        batch_size=1,
        learning_rate=5e-3,
        warmup_steps=0,
        beta=0.5,
    )
    work = HELPDESK.spec(), HELPDESK.simulator(), HELPDESK.reward()
    about = demos, work, cases, ["look_up_request", "look_up_record"], tmp_path / "new"
    found = prefer(job, manifest, tmp_path / "base", *about, worker=Idle())  # type: ignore[arg-type]
    assert found is not None
    steps = sum(bool(m.get("tool_calls")) for demo in demos for m in demo.messages)
    # The closing words of both mean the same, so they are no pair.
    assert found["pairs"] == steps and found["points"] == steps + len(demos)
    losses = list(found["losses"].values())
    print(losses, found["right_first"])
    assert sum(losses[-steps:]) < sum(losses[:steps])
    assert list(found["right_first"].values())[-1] == 1


def test_a_small_model_practises_for_the_points_of_a_rubric(tmp_path: Path) -> None:
    """It knows a full and a poor answer to each task, and practice makes it prefer the full one."""
    pytest.importorskip("trl")
    from autonode_testbench.tiny import make_tiny_model

    cases = [memos.memo(1, 1), memos.memo(1, 8)]
    task = memos.SPEC.public_view()
    shown = [
        Demonstration(
            [*opening_messages(task, case.inputs), {"role": "assistant", "content": f}], []
        )
        for case in cases
        if case.rubric is not None
        for f in (case.rubric.reference, "I do not know.")
    ]
    manifest = make_tiny_model(tmp_path / "base", [json.dumps(vars(one)) for one in shown])
    grader = memos.proven(memos.Reader("second"))
    work = memos.SPEC, memos.SIMULATOR, grader
    first = TrainingJob(
        base=manifest.digest(),
        dataset_id="local",
        epochs=100,
        batch_size=1,
        learning_rate=5e-3,
        lora_rank=32,
        lora_alpha=64,
        save_every=1000,
    )
    base = manifest, tmp_path / "base"
    _, taught = teach(Method.SFT, first, Lesson(shown), base, work, tmp_path / "taught")
    start = taught, tmp_path / "taught" / "model"
    job = ReinforcementJob(
        base=taught.digest(),
        dataset_id="local",
        steps=20,
        attempts=8,
        cases_per_step=1,
        batch_size=8,
        max_reply_tokens=60,
        warmup_steps=0,
        learning_rate=2e-3,
    )
    lesson = Lesson(cases=cases)
    metrics, _ = teach(Method.REINFORCEMENT, job, lesson, start, work, tmp_path / "new")
    # With so few answers the watch may see a serious error more by chance, and then it stops early.
    assert metrics["steps"] >= 10
    assert metrics["steps"] == 20 if metrics["stopped"] is None else "trusted" in metrics["stopped"]
    [path] = (tmp_path / "new").rglob("marks.jsonl")
    marks = [json.loads(line) for line in path.read_text().splitlines()]
    # Its last attempts may be what made it stop.
    attempted = {8 * metrics["steps"], 8 * (metrics["steps"] + (metrics["stopped"] is not None))}
    assert len(marks) in attempted and all(len(mark["findings"]) >= 4 for mark in marks)
    # The trainer was paid exactly the rubric's points.
    paid = [mark["reward"] for mark in marks]
    assert paid == [-1 if mark["errors"] else mark["points"] for mark in marks]
    print("points at first and at last:", sum(paid[:48]) / 48, sum(paid[-48:]) / 48)
    assert sum(paid[-48:]) > sum(paid[:48])


def test_choosing_tasks_by_difficulty_teaches_more_and_loses_nothing() -> None:
    """The same model and number of attempts, measured on other cases. practice_trial.py repeats
    it with other models."""
    pytest.importorskip("trl")
    import practice_trial

    found = practice_trial.trial(0)
    print(found)
    before, in_turn, chosen = found["before"], found["in_turn"], found["chosen"]
    assert chosen["torn"] > before["torn"] + 0.2 and chosen["torn"] >= in_turn["torn"]
    assert min(before["sure"], chosen["sure"]) > 0.95 and not chosen["stopped"]
