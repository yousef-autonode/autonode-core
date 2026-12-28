"""Learning from a teacher word by word: the student writes, and the teacher says how likely each
word was. This needs two models that share a vocabulary. Where they do not, use the teacher's
answers as examples instead (teacher.py). The training loop is TRL's DistillationTrainer.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from autonode_core.errors import ContractError
from autonode_core.models.manifest import ModelManifest
from autonode_core.training.self_distill import MAX_DRIFT, Decision
from autonode_core.training.sft import LAYERS, TrainingJob, time_limit


class TokenDistillationJob(TrainingJob):
    teacher: str = Field(min_length=1)
    learning_rate: float = Field(default=5e-5, gt=0)
    max_reply_tokens: int = Field(default=160, ge=1)
    # 0 follows the teacher's whole distribution, 1 only where the student already puts weight.
    beta: float = Field(default=0.5, ge=0, le=1)
    temperature: float = Field(default=1.0, gt=0)
    # Writing replies with vLLM is much faster, but a large teacher leaves no room for it.
    use_vllm: bool = False


def vocabulary_problems(
    student: Mapping[str, int],
    teacher: Mapping[str, int],
    used: Sequence[tuple[Sequence[int], Sequence[int]]],
) -> list[str]:
    """Why the two models can't be compared word by word. Empty if they can.

    used holds the same texts as both tokenizers split them. A number that means different things to
    the two models is harmless only as long as no text uses it.
    """
    problems = []
    if any(list(ours) != list(theirs) for ours, theirs in used):
        problems.append("the tokenizers split the same text differently")
    ours, theirs = ({i: word for word, i in side.items()} for side in (student, teacher))
    seen = {i for texts in used for side in texts for i in side}
    differ = sorted(i for i in seen if ours.get(i) != theirs.get(i))
    if differ:
        problems.append(f"{len(differ)} numbers stand for different words, such as {differ[0]}")
    return problems


def distill_tokens(
    job: TokenDistillationJob,
    student: tuple[ModelManifest, Path],
    teacher: tuple[ModelManifest, Path],
    points: Sequence[Decision],
    output: Path,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from trl import DistillationConfig, DistillationTrainer

    (manifest, folder), (teacher_manifest, teacher_folder) = student, teacher
    if manifest.digest() != job.base or teacher_manifest.digest() != job.teacher:
        raise ContractError("wrong_base", "the job names other models")
    tokenizer = AutoTokenizer.from_pretrained(folder)
    theirs = AutoTokenizer.from_pretrained(teacher_folder)
    prompts = [point.student for point in points]

    def split(with_: Any, text: str) -> list[int]:
        ids: list[int] = with_.encode(text, add_special_tokens=False)
        return ids

    used = [(split(tokenizer, text), split(theirs, text)) for text in prompts]
    problems = vocabulary_problems(tokenizer.get_vocab(), theirs.get_vocab(), used)
    if problems:
        raise ContractError("incompatible_teacher", "; ".join(problems))
    longest = max(len(ours) for ours, _ in used)
    if longest + job.max_reply_tokens > job.max_tokens:
        raise ContractError("too_long", f"{longest} prompt tokens, limit {job.max_tokens}")

    cuda = torch.cuda.is_available()
    config = DistillationConfig(
        output_dir=str(output),
        num_train_epochs=job.epochs,
        per_device_train_batch_size=job.batch_size,
        learning_rate=job.learning_rate,
        warmup_steps=job.warmup_steps,
        lr_scheduler_type="cosine",
        seed=job.seed,
        bf16=cuda,
        gradient_checkpointing=True,
        max_completion_length=job.max_reply_tokens,
        beta=job.beta,
        temperature=job.temperature,
        use_vllm=job.use_vllm,
        vllm_max_model_length=job.max_tokens,
        logging_steps=1,
        save_strategy="steps",
        save_steps=job.save_every,
        save_total_limit=1,
        report_to="none",
        disable_tqdm=True,
    )

    def load(place: Path, about: ModelManifest) -> Any:
        model = AutoModelForImageTextToText.from_pretrained(place, dtype=about.precision)
        return model.to("cuda") if cuda else model

    tokenizer.padding_side = "left"
    trainer = DistillationTrainer(
        model=load(folder, manifest),
        teacher_model=load(teacher_folder, teacher_manifest),
        args=config,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list([{"prompt": prompt} for prompt in prompts]),
        peft_config=LoraConfig(
            r=job.lora_rank, lora_alpha=job.lora_alpha, target_modules=LAYERS, bias="none"
        ),
        callbacks=[time_limit(job.max_minutes * 60)],
    )
    trainable = [name for name, weight in trainer.model.named_parameters() if weight.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise ContractError("wrong_parameters", "only adapter weights may be trained")
    drift = _check_alignment(trainer, prompts[: job.batch_size])
    print("alignment", drift, flush=True)
    trainer.train()
    history = trainer.state.log_history
    trainer.save_model(str(output / "adapter"))
    return {
        "alignment": drift,
        "steps": trainer.state.global_step,
        "planned_steps": trainer.state.max_steps,
        # How far apart the two models are, averaged over the words the student wrote.
        "losses": {e["step"]: e["loss"] for e in history if "loss" in e},
        "trained_layers": len(trainable) // 2,
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if cuda else None,
        "seconds": round(history[-1].get("train_runtime", 0)),
    }


def _check_alignment(trainer: Any, prompts: Sequence[str]) -> dict[str, float]:
    """Compare the teacher's padded, batched scores with scoring each example alone."""
    import torch

    model = trainer.accelerator.unwrap_model(next(iter(trainer.teacher_models.values())))
    batch = trainer._prepare_inputs([{"prompt": prompt} for prompt in prompts])
    worst = 0.0
    with torch.no_grad():
        ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], 1)
        mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], 1)
        width = batch["completion_ids"].size(1)
        head = model.get_output_embeddings()
        together = head(trainer._get_last_hidden_state(model, ids, mask, width))
        for row in range(ids.size(0)):
            count = int(batch["completion_mask"][row].sum())
            whole = ids[row][mask[row].bool()][None]
            alone = model(input_ids=whole, use_cache=False).logits[0, -count - 1 : -1]
            a, b = alone.float().softmax(-1), together[row, :count].float().softmax(-1)
            worst = max(worst, float((a - b).abs().sum(-1).mean() / 2))
    if worst > MAX_DRIFT:
        raise ContractError("misaligned", f"batched and single scores differ by {worst:.3f}")
    return {"teacher": round(worst, 4)}
