"""Expert preference: at every step of an expert's work, the model's own other choices are weighed
against what the expert did. It needs a model that already knows the work, so supervised training
comes first. The training loop is TRL's DPOTrainer.
"""

from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field

from autonode_core import progress
from autonode_core.errors import ContractError
from autonode_core.models.agent import template_messages
from autonode_core.models.engine import meaning
from autonode_core.models.manifest import ModelManifest, load_weights
from autonode_core.models.template import load_tokenizer, reader
from autonode_core.training.demonstrations import Demonstration, Render
from autonode_core.training.sft import TrainingJob, adapter_config, renderer, time_limit
from autonode_core.training.workers import LocalWorker, Worker
from autonode_core.workflows import TaskSpec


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


def points_of(demo: Demonstration, render: Render, end_of_turn: str, read: Any) -> list[_Point]:
    plain, found = template_messages(demo.messages), []
    for index, message in enumerate(plain):
        if message["role"] != "assistant":
            continue
        prompt = render(plain[:index], demo.tools, True)
        whole = render(plain[: index + 1], demo.tools, False)
        if not whole.startswith(prompt):
            raise ContractError("template_mismatch", "the template rewrites earlier turns")
        reply = whole[len(prompt) : whole.rfind(end_of_turn) + len(end_of_turn)]
        _, calls = read(reply.removesuffix(end_of_turn), demo.tools)
        found.append(_Point(prompt, reply, meaning(calls), demo.tools))
    return found


def worse(
    point: _Point,
    written: Sequence[str],
    read: Any,
    valid: Callable[[str, Any], bool],
    reads: Collection[str],
) -> list[str]:
    """The replies that really choose something else than the expert, the most frequent first.

    Left out are those that mean the same, that could not be carried out, and that only look
    something up: that may be another good way.
    """
    counted: Counter[str] = Counter()
    first: dict[str, str] = {}
    for text in written:
        _, calls = read(text, point.tools)
        meant = meaning(calls)
        if meant == point.calls or (not meant and "<tool_call>" in text):
            continue
        if any(name in reads or not valid(name, arguments) for name, arguments in meant):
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
) -> list[Pair]:
    def valid(name: str, arguments: Any) -> bool:
        try:
            spec.check_action(name, arguments)
        except (ContractError, AttributeError, TypeError):
            return False
        return True

    stop = tokenizer.eos_token
    made = []
    progress.expect(len(points))
    for number, point in enumerate(points):
        ids = tokenizer.encode(point.prompt, add_special_tokens=False)
        if len(ids) + job.max_reply_tokens > job.max_tokens:
            raise ContractError("too_long", f"{len(ids)} prompt tokens, limit {job.max_tokens}")
        replies = worker.sample(-1, [ids] * job.samples, job.seed * 100_003 + number)
        texts = [tokenizer.decode(reply, skip_special_tokens=False) for reply, _ in replies]
        # One that was cut off did not choose anything.
        whole = [text.removesuffix(stop) for text in texts if text.endswith(stop)]
        for text in worse(point, whole, read, valid, reads)[: job.per_step]:
            made.append(Pair(point.prompt, point.reply, text + stop))
        progress.add()
    return made


def prefer(
    job: PreferenceJob,
    manifest: ModelManifest,
    folder: Path,
    demos: Sequence[Demonstration],
    spec: TaskSpec,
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
    made = pairs(job, points, tokenizer, read, spec, own, reads)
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
