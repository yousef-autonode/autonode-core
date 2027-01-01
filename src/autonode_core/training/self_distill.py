"""Self-distillation: the model learns to do unaided what it can already do with a correction.

Teacher and student are the same model. Only the teacher's prompt holds the correction, and the
student writes the replies that both are compared on. The training loop is TRL's SDFTTrainer.
"""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field

from autonode_core.errors import ContractError
from autonode_core.models.agent import template_messages
from autonode_core.models.manifest import ModelManifest, load_weights
from autonode_core.models.template import load_tokenizer
from autonode_core.training.demonstrations import Demonstration, Render
from autonode_core.training.sft import TrainingJob, adapter_config, time_limit
from autonode_core.training.shown import Shown, tell_batches
from autonode_core.training.teacher import instruct

# Two ways of running the same model differ by rounding. More than this is a real misalignment.
MAX_DRIFT = 0.05


class SelfDistillationJob(TrainingJob):
    learning_rate: float = Field(default=5e-5, gt=0)
    max_reply_tokens: int = Field(default=160, ge=1)
    # 0 follows the teacher's whole distribution, 1 only where the student already puts weight.
    alpha: float = Field(default=0.5, ge=0, le=1)
    top_tokens: int = Field(default=100, ge=1)
    max_minutes: float = Field(default=28, gt=0)
    # The control: a teacher that sees no more than the student has nothing to teach.
    corrections: bool = True


@dataclass(frozen=True)
class Decision:
    """One reply to write, as the exact text each side sees before writing it."""

    student: str
    teacher: str


def decisions(demo: Demonstration, note: str | None, render: Render) -> list[Decision]:
    """Every point in a verified attempt where the model had to answer.

    note is the correction. Without one, both sides see the same.
    """
    plain = template_messages(demo.messages)
    if note is not None and any(note in str(message.get("content")) for message in plain):
        raise ContractError("correction_leaked", "the student's side holds the correction")
    told = plain if note is None else instruct(plain, note)
    points = []
    # Without instructions of its own, the agent's conversation is one longer with the note.
    shift = len(told) - len(plain)
    for index in demo.learned():
        student = render(plain[:index], demo.tools, True)
        points.append(Decision(student, render(told[: index + shift], demo.tools, True)))
    return points


def self_distill(
    job: SelfDistillationJob,
    manifest: ModelManifest,
    folder: Path,
    points: Sequence[Decision],
    output: Path,
    shown: Shown | None = (),
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from trl.experimental.sdft import SDFTConfig, SDFTTrainer
    from trl.experimental.sdft.sdft_trainer import DemonstrationTeacherContextBuilder

    if manifest.digest() != job.base:
        raise ContractError("wrong_base", "the job names another base model")

    class Rendered(DemonstrationTeacherContextBuilder):  # type: ignore[misc]
        """The teacher's prompt is already complete. TRL's own version would add the correction
        after the point where the reply starts, and refuses prompts that end in a tool result."""

        def _compose_teacher_prompt(self, prompt: Any, privileged_context: Any) -> Any:
            return privileged_context

    config = SDFTConfig(
        output_dir=str(output),
        num_train_epochs=job.epochs,
        per_device_train_batch_size=job.batch_size,
        learning_rate=job.learning_rate,
        warmup_steps=job.warmup_steps,
        lr_scheduler_type="cosine",
        seed=job.seed,
        # Without a graphics card everything still works, only slowly. Used to check the path.
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        # The default cuts prompts to 512 tokens without a word, losing the instructions.
        max_prompt_length=None,
        max_completion_length=job.max_reply_tokens,
        # The default writes eight replies to one prompt per step, for eight times the steps.
        num_generations=1,
        use_vllm=torch.cuda.is_available(),
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.35,
        vllm_max_model_length=job.max_tokens,
        teacher_model_kind="base",
        distillation_mode="topk_logits",
        distillation_topk=job.top_tokens,
        distillation_alpha=job.alpha,
        distillation_add_tail=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=job.save_every,
        save_total_limit=1,
        report_to="none",
        disable_tqdm=True,
    )
    tokenizer = load_tokenizer(folder, manifest)
    longest = max(len(tokenizer.encode(p.teacher, add_special_tokens=False)) for p in points)
    if longest + job.max_reply_tokens > job.max_tokens:
        raise ContractError("too_long", f"{longest} prompt tokens, limit {job.max_tokens}")
    model = load_weights(manifest, folder)
    trainer = SDFTTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(
            [{"prompt": p.student, "privileged_context": p.teacher} for p in points]
        ),
        peft_config=adapter_config(job, manifest, model),
        callbacks=[time_limit(job.max_minutes * 60)],
    )
    trainer.teacher_context_builder = Rendered(trainer)
    trainable = [name for name, weight in trainer.model.named_parameters() if weight.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise ContractError("wrong_parameters", "only adapter weights may be trained")

    checks = _check_alignment(trainer, points[: job.batch_size])
    print("alignment", checks, flush=True)
    tell_batches(trainer, shown)
    trainer.train()
    history = trainer.state.log_history
    trainer.save_model(str(output / "adapter"))
    return {
        "alignment": checks,
        "steps": trainer.state.global_step,
        "planned_steps": trainer.state.max_steps,
        "losses": {e["step"]: e["loss"] for e in history if "loss" in e},
        "trained_layers": len(trainable) // 2,
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)
        if torch.cuda.is_available()
        else None,
        "seconds": round(history[-1].get("train_runtime", 0)),
    }


def _check_alignment(trainer: Any, points: Sequence[Decision]) -> dict[str, float]:
    """Compare TRL's padded, batched scores with scoring each example alone, for both sides.

    Student and teacher prompts differ in length, so a mistake here would compare the wrong words.
    """
    import torch

    inputs = [{"prompt": p.student, "privileged_context": p.teacher} for p in points]
    model, device = trainer.model, trainer.accelerator.device
    drift = {"student": 0.0, "teacher": 0.0}
    with torch.no_grad(), trainer.accelerator.autocast():
        batch = trainer._prepare_training_batch(inputs)
        both = trainer._compute_teacher_student_logits(model, trainer.teacher_model, batch)
        for row, point in enumerate(points):
            count = int(batch["completion_mask"][row].sum())
            reply = batch["completion_ids"][row, :count]
            for side, text, together in (
                ("student", point.student, both.student_logits),
                ("teacher", point.teacher, both.teacher_logits),
            ):
                prompt = trainer._tokenizer(text, return_tensors="pt")["input_ids"][0].to(device)
                ids = torch.cat([prompt, reply])[None]
                teaching = side == "teacher"
                switch = trainer._get_teacher_context_for_self_distillation
                with switch() if teaching else nullcontext():
                    alone = model(input_ids=ids, use_cache=False).logits[0, -count - 1 : -1]
                a = alone.float().softmax(-1)
                b = together[row, :count].float().softmax(-1)
                drift[side] = max(drift[side], float((a - b).abs().sum(-1).mean() / 2))
    if max(drift.values()) > MAX_DRIFT:
        raise ContractError("misaligned", f"batched and single scores differ: {drift}")
    return {side: round(value, 4) for side, value in drift.items()}
