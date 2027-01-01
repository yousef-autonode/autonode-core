"""Expert preference: at every step of an expert's work, the model's own other choices are weighed
against what the expert did. It needs a model that already knows the work, so supervised training
comes first. The training loop is TRL's DPOTrainer.
"""

from collections import Counter
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field

from autonode_core import progress
from autonode_core.environments import Action, Case, Finish, Simulator, ToolCall, run_attempt
from autonode_core.errors import ContractError
from autonode_core.evaluation import Grader, grade
from autonode_core.models.agent import opening_messages, template_messages
from autonode_core.models.engine import meaning
from autonode_core.models.manifest import ModelManifest, load_weights
from autonode_core.models.template import load_tokenizer, reader
from autonode_core.training.demonstrations import Demonstration, Render
from autonode_core.training.sft import TrainingJob, adapter_config, renderer, time_limit
from autonode_core.training.shown import tell_batches
from autonode_core.training.workers import LocalWorker, Worker
from autonode_core.workflows import FieldType, TaskSpec


class PreferenceJob(TrainingJob):
    learning_rate: float = Field(default=5e-5, gt=0)
    max_reply_tokens: int = Field(default=160, ge=1)
    # How often the model is asked at each step, and how many of its other choices are used.
    samples: int = Field(default=4, ge=1)
    per_step: int = Field(default=1, ge=1)
    # How closely it stays to the model it started from.
    beta: float = Field(default=0.1, gt=0)
    # The weight of also learning the expert's own step, so that it does not drift from both.
    anchor: float = Field(default=0.1, ge=0)


@dataclass(frozen=True)
class Pair:
    prompt: str
    chosen: str
    rejected: str


@dataclass(frozen=True)
class _Point:
    """A step of an expert's work, as the exact text the model sees and would write."""

    prompt: str
    reply: str
    calls: list[tuple[str, Any]]
    tools: list[dict[str, Any]]
    # The request it belongs to, by the message that opens it.
    opening: str = ""


# Whether the work still ends right if, at this place of the expert's work, another choice is made.
# It gets the request, the number of calls before, and the calls and the words of the choice.
AsGood = Callable[[str, int, list[tuple[str, Any]], str], bool]


def as_good(
    points: Sequence[_Point], work: tuple[TaskSpec, Simulator, Grader], cases: Sequence[Case]
) -> AsGood:
    """Tries a choice in the simulator, and lets the training's own judge look at the result.

    A choice that the expert made later takes that place, and any other one takes the place of the
    expert's step. What comes after is the expert's."""
    spec, simulator, judge = work
    known = {_opening(case): case for case in cases}
    done: dict[str, list[tuple[str, Any]]] = {}
    for point in points:
        done.setdefault(point.opening, []).extend(point.calls)

    def found(opening: str, before: int, calls: list[tuple[str, Any]], words: str) -> bool:
        case = known.get(opening)
        if case is None or case.rubric is not None:
            # An AI judge is not asked about every choice.
            return False
        ours = done[opening]
        rest = list(ours[before:])
        if all(call in rest for call in calls):
            for call in calls:
                rest.remove(call)
        else:
            rest = rest[max(1, len(calls)) :]
        if not calls:
            rest = []
        tools = {tool.name for tool in spec.tools}
        steps = [
            ToolCall(tool=name, arguments=arguments)
            for name, arguments in [*ours[:before], *calls, *rest]
            if name in tools
        ]
        left: Iterator[Action] = iter((*steps, Finish(message=words)))
        receipt = run_attempt(spec, simulator, case, lambda view: next(left)).receipt
        score = grade(judge, receipt)
        return score.success and not (score.errors or score.invalid or score.missed)

    return found


def _opening(case: Case) -> str:
    return str(opening_messages({"instructions": ""}, case.inputs)[1]["content"])


def _free_text(spec: TaskSpec, one: list[tuple[str, Any]], other: list[tuple[str, Any]]) -> bool:
    """Whether the two differ only in sentences. Nobody can tell here which of them is better."""
    if [name for name, _ in one] != [name for name, _ in other]:
        return False
    sentences = {
        (tool.name, field.name)
        for tool in spec.tools
        for field in tool.parameters
        if field.type is FieldType.STRING and field.choices is None
    }
    for (name, ours), (_, theirs) in zip(one, other, strict=True):
        for key in ours.keys() | theirs.keys():
            pair = ours.get(key), theirs.get(key)
            if pair[0] != pair[1] and not (
                (name, key) in sentences and all(len(str(v or "").split()) > 3 for v in pair)
            ):
                return False
    return True


def points_of(demo: Demonstration, render: Render, end_of_turn: str, read: Any) -> list[_Point]:
    plain, found = template_messages(demo.messages), []
    for index in demo.learned():
        prompt = render(plain[:index], demo.tools, True)
        whole = render(plain[: index + 1], demo.tools, False)
        if not whole.startswith(prompt):
            raise ContractError("template_mismatch", "the template rewrites earlier turns")
        reply = whole[len(prompt) : whole.rfind(end_of_turn) + len(end_of_turn)]
        _, calls = read(reply.removesuffix(end_of_turn), demo.tools)
        found.append(_Point(prompt, reply, meaning(calls), demo.tools, demo.opening))
    return found


def worse(
    point: _Point,
    written: Sequence[str],
    read: Any,
    valid: Callable[[str, Any], bool],
    reads: Collection[str],
    equal: Callable[[list[tuple[str, Any]], str], bool] = lambda calls, words: False,
) -> list[str]:
    """The replies that really choose something else than the expert, the most frequent first.

    Left out are those that mean the same, that could not be carried out, and that only look
    something up: that may be another good way. equal says which others are just as good.
    """
    counted: Counter[str] = Counter()
    first: dict[str, str] = {}
    for text in written:
        words, calls = read(text, point.tools)
        meant = meaning(calls)
        if meant == point.calls or (not meant and "<tool_call>" in text):
            continue
        if any(name in reads or not valid(name, arguments) for name, arguments in meant):
            continue
        if equal(meant, words):
            continue
        key = repr(meant)
        counted[key] += 1
        first.setdefault(key, text)
    return [first[key] for key, _ in counted.most_common()]


def pairs(
    job: PreferenceJob,
    points: Sequence[_Point],
    tokenizer: Any,
    read: Any,
    spec: TaskSpec,
    worker: Worker,
    reads: Collection[str],
    still_right: AsGood | None = None,
) -> list[Pair]:
    def valid(name: str, arguments: Any) -> bool:
        try:
            spec.check_action(name, arguments)
        except (ContractError, AttributeError, TypeError):
            return False
        return True

    stop = tokenizer.eos_token
    made = []
    before: Counter[str] = Counter()
    progress.expect(len(points))
    for number, point in enumerate(points):
        ids = tokenizer.encode(point.prompt, add_special_tokens=False)
        if len(ids) + job.max_reply_tokens > job.max_tokens:
            raise ContractError("too_long", f"{len(ids)} prompt tokens, limit {job.max_tokens}")
        replies = worker.sample(-1, [ids] * job.samples, job.seed * 100_003 + number)
        texts = [tokenizer.decode(reply, skip_special_tokens=False) for reply, _ in replies]
        # One that was cut off did not choose anything.
        whole = [text.removesuffix(stop) for text in texts if text.endswith(stop)]
        place = before[point.opening]
        before[point.opening] += len(point.calls)

        def equal(
            calls: list[tuple[str, Any]], words: str, point: _Point = point, place: int = place
        ) -> bool:
            if calls and _free_text(spec, point.calls, calls):
                return True
            return still_right is not None and still_right(point.opening, place, calls, words)

        for text in worse(point, whole, read, valid, reads, equal)[: job.per_step]:
            made.append(Pair(point.prompt, point.reply, text + stop))
        progress.add()
    return made


def prefer(
    job: PreferenceJob,
    manifest: ModelManifest,
    folder: Path,
    demos: Sequence[Demonstration],
    work: tuple[TaskSpec, Simulator, Grader],
    cases: Sequence[Case],
    reads: Collection[str],
    output: Path,
    worker: Worker | None = None,
) -> dict[str, Any] | None:
    """None if the model never chose anything else than the experts."""
    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    if manifest.digest() != job.base:
        raise ContractError("wrong_base", "the job names another base model")
    tokenizer = load_tokenizer(folder, manifest)
    read, render = reader(manifest.tool_format), renderer(tokenizer)
    points = [p for demo in demos for p in points_of(demo, render, tokenizer.eos_token, read)]
    torch.manual_seed(job.seed)
    own = worker or LocalWorker(folder, manifest, job.max_reply_tokens)
    made = pairs(job, points, tokenizer, read, work[0], own, reads, as_good(points, work, cases))
    del own
    print(f"{len(made)} other choices at {len(points)} steps", flush=True)
    if not made:
        return None
    cuda = torch.cuda.is_available()
    model = load_weights(manifest, folder)
    config = DPOConfig(
        output_dir=str(output),
        num_train_epochs=job.epochs,
        per_device_train_batch_size=job.batch_size,
        learning_rate=job.learning_rate,
        warmup_steps=min(job.warmup_steps, len(made) // job.batch_size),
        lr_scheduler_type="cosine",
        seed=job.seed,
        bf16=cuda,
        gradient_checkpointing=True,
        max_length=None,
        beta=job.beta,
        loss_type=["sigmoid", "sft"],
        loss_weights=[1.0, job.anchor],
        logging_steps=1,
        save_strategy="steps",
        save_steps=job.save_every,
        save_total_limit=1,
        report_to="none",
        disable_tqdm=True,
    )
    trainer = DPOTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list([vars(pair) for pair in made]),
        peft_config=adapter_config(job, manifest, model),
        callbacks=[time_limit(job.max_minutes * 60)],
    )
    trainable = [name for name, weight in trainer.model.named_parameters() if weight.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise ContractError("wrong_parameters", "only adapter weights may be trained")
    # The end of a prompt holds what the model had to answer.
    told = [
        {"asked": one.prompt[-1500:], "taught": one.chosen, "instead_of": one.rejected}
        for one in made
    ]
    tell_batches(trainer, told)
    trainer.train()
    history = trainer.state.log_history
    trainer.save_model(str(output / "adapter"))
    return {
        "pairs": len(made),
        "points": len(points),
        "steps": trainer.state.global_step,
        "planned_steps": trainer.state.max_steps,
        "losses": {e["step"]: e["loss"] for e in history if "loss" in e},
        # How often it puts the expert's step first, by training step.
        "right_first": {
            e["step"]: e["rewards/accuracies"] for e in history if "rewards/accuracies" in e
        },
        "trained_layers": len(trainable) // 2,
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if cuda else None,
        "seconds": round(history[-1].get("train_runtime", 0)),
    }
