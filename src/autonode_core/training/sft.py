"""Supervised fine-tuning with TRL. Runs on a GPU worker, so heavy imports stay inside."""

import json
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from autonode_core import live, progress
from autonode_core.contracts.base import Contract, Digest, Identifier
from autonode_core.errors import ContractError
from autonode_core.models.agent import template_tools
from autonode_core.models.manifest import ModelManifest, file_digest, load_weights
from autonode_core.models.template import load_tokenizer
from autonode_core.models.vllm import DRAFT_HEAD
from autonode_core.training.demonstrations import (
    Demonstration,
    Encoded,
    Render,
    encode,
    segments,
)
from autonode_core.training.shown import Shown, tell_batches

# Gates with one number per attention head, too small for an adapter to be worth it.
_LEFT_ALONE = frozenset({"in_proj_a", "in_proj_b"})


def adapter_config(job: "TrainingJob", manifest: ModelManifest, model: Any) -> Any:
    """Adapters for every linear layer in the model's repeated blocks, whatever it calls them."""
    import torch
    from peft import LoraConfig

    # Text layers only. The image encoder has layers of the same names.
    where = r".*language_model.*\." if manifest.reads_images else r".*\."
    names = {
        name.rsplit(".", 1)[-1]
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear)
        and re.search(r"\.\d+\.", name)
        and re.match(where, name)
    } - _LEFT_ALONE
    if not names:
        raise ContractError("unfit_base", "no layer was found that an adapter could change")
    layers = "|".join(sorted(map(re.escape, names)))
    return LoraConfig(
        r=job.lora_rank,
        lora_alpha=job.lora_alpha,
        target_modules=f"{where}({layers})",
        bias="none",
    )


class TrainingJob(Contract):
    """Everything that decides the result, so the run can be repeated."""

    base: Digest
    dataset_id: Identifier
    seed: int = 0
    epochs: int = Field(default=2, ge=1)
    batch_size: int = Field(default=8, ge=1)
    # Batches before each update, for examples so long that few fit at once. Supervised only.
    accumulate: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0)
    warmup_steps: int = Field(default=10, ge=0)
    max_tokens: int = Field(default=4096, ge=1)
    save_every: int = Field(default=50, ge=1)
    lora_rank: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    max_minutes: float = Field(default=60, gt=0)


def time_limit(seconds: float) -> Any:
    """Ends training after this long, so that what was learned is saved before the worker ends.

    An open Progress stops it much earlier if it is clear that the time is too short.
    """
    import time

    from transformers import TrainerCallback

    class TimeLimit(TrainerCallback):  # type: ignore[misc]
        def on_train_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
            self.ends = time.monotonic() + seconds
            progress.expect(state.max_steps - state.global_step, seconds)
            live.about(steps=state.max_steps)

        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **_: Any) -> None:
            if logs and "loss" in logs:
                live.point(state.global_step, {"loss": float(logs["loss"])})

        def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
            progress.add()
            if time.monotonic() > self.ends:
                print(f"time is up after step {state.global_step}", flush=True)
                control.should_training_stop = True

    return TimeLimit()


def renderer(tokenizer: Any) -> Render:
    """The model's own chat template, set up as it is when serving."""

    def render(messages: Any, tools: Any, start_reply: bool) -> str:
        text: str = tokenizer.apply_chat_template(
            messages,
            tools=template_tools(tools),
            tokenize=False,
            add_generation_prompt=start_reply,
            enable_thinking=False,
        )
        return text

    return render


def encode_all(
    folder: Path, manifest: ModelManifest, demos: Sequence[Demonstration], max_tokens: int
) -> list[Encoded]:
    tokenizer = load_tokenizer(folder, manifest)
    render = renderer(tokenizer)

    def tokenize(text: str) -> list[int]:
        ids: list[int] = tokenizer.encode(text, add_special_tokens=False)
        return ids

    end = tokenizer.eos_token
    encoded = [encode(segments(demo, render, end), tokenize, max_tokens) for demo in demos]
    trained = [token for token in encoded[0].labels if token >= 0]
    print("first example, trained text only:", repr(tokenizer.decode(trained)), flush=True)
    return encoded


def train(
    job: TrainingJob,
    manifest: ModelManifest,
    folder: Path,
    examples: Sequence[Encoded],
    output: Path,
    stop_after: int | None = None,
    shown: Shown | None = (),
) -> dict[str, Any]:
    """Train an adapter, continuing from the newest checkpoint in output if there is one.

    stop_after ends the run early, as losing the worker would. shown is each example as people who
    watch should see it.
    """
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    if manifest.digest() != job.base:
        raise ContractError("wrong_base", "the job names another base model")

    class StopEarly(TrainerCallback):  # type: ignore[misc]
        def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
            if state.global_step == stop_after:
                control.should_save = control.should_training_stop = True

    model = load_weights(manifest, folder)
    config = SFTConfig(
        output_dir=str(output),
        num_train_epochs=job.epochs,
        per_device_train_batch_size=job.batch_size,
        gradient_accumulation_steps=job.accumulate,
        learning_rate=job.learning_rate,
        warmup_steps=job.warmup_steps,
        lr_scheduler_type="cosine",
        seed=job.seed,
        # Mixed precision needs a card made for it. Elsewhere everything runs as loaded.
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        max_length=None,
        packing=False,
        logging_steps=1,
        save_strategy="steps",
        save_steps=job.save_every,
        save_total_limit=2,
        report_to="none",
        disable_tqdm=True,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        processing_class=load_tokenizer(folder, manifest),
        train_dataset=Dataset.from_list([vars(example) for example in examples]),
        peft_config=adapter_config(job, manifest, model),
        callbacks=[StopEarly(), time_limit(job.max_minutes * 60)],
    )
    trainable = [name for name, weight in trainer.model.named_parameters() if weight.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise ContractError("wrong_parameters", "only adapter weights may be trained")

    tell_batches(trainer, shown)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = get_last_checkpoint(str(output))
    trainer.train(resume_from_checkpoint=checkpoint)
    # The second adapter matrix starts at zero, so a zero here means a layer never learned.
    idle = [
        name
        for name, weight in trainer.model.named_parameters()
        if "lora_B" in name and not weight.any()
    ]
    if idle:
        raise ContractError("untrained_layers", f"{len(idle)} adapter layers did not change")
    losses = {e["step"]: e["loss"] for e in trainer.state.log_history if "loss" in e}
    trainer.save_model(str(output / "adapter"))
    return {
        "steps": trainer.state.global_step,
        "planned_steps": trainer.state.max_steps,
        "resumed_from": checkpoint,
        "losses": losses,
        "trained_layers": len(trainable) // 2,
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        "seconds": round(trainer.state.log_history[-1].get("train_runtime", 0)),
    }


def export(manifest: ModelManifest, folder: Path, adapter: Path, target: Path) -> ModelManifest:
    """Fold the adapter into the base weights, giving a model that stands on its own."""
    from peft import PeftModel

    base = load_weights(manifest, folder)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    shutil.rmtree(target, ignore_errors=True)
    merged.save_pretrained(target)
    for name in manifest.files:
        # The tokenizer, template and settings are the base model's, byte for byte.
        if not name.endswith((".safetensors", ".safetensors.index.json")):
            shutil.copyfile(folder / name, target / name)
    add_draft_head(folder, target)
    files = {p.name: file_digest(p) for p in sorted(target.iterdir()) if p.is_file()}
    return manifest.model_copy(update={"files": files, "derived_from": manifest.digest()})


def add_draft_head(base: Path, target: Path) -> None:
    """Saving the merged model leaves out the head it drafts with, so copy the base model's."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    head: dict[str, Any] = {}
    for shard in sorted(base.glob("*.safetensors")):
        with safe_open(shard, "pt") as tensors:
            head |= {k: tensors.get_tensor(k) for k in tensors.keys() if k.startswith("mtp.")}
    if not head:
        return
    index = target / "model.safetensors.index.json"
    if index.exists():
        places = json.loads(index.read_text())
    else:
        with safe_open(target / "model.safetensors", "pt") as tensors:
            places = {
                "metadata": {},
                "weight_map": dict.fromkeys(tensors.keys(), "model.safetensors"),
            }
    save_file(head, target / DRAFT_HEAD, {"format": "pt"})
    places["weight_map"] |= dict.fromkeys(head, DRAFT_HEAD)
    index.write_text(json.dumps(places, indent=2))
