"""Reinforcement learning with GRPO: attempts at the same case are compared with each other.

TRL computes the update. The attempts, the text format, the grading and the stopping rules are
this project's own, so training sees what serving would. Runs on a GPU worker.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from autonode_core.environments import Case, Limits, Simulator
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, Grader
from autonode_core.models.agent import opening_messages
from autonode_core.models.manifest import ModelManifest
from autonode_core.models.vllm import tool_call_parser
from autonode_core.training.rollouts import (
    Codec,
    RewardWatch,
    collect,
    outcome_reward,
    require_fresh,
)
from autonode_core.training.sft import LAYERS, TrainingJob, renderer, time_limit
from autonode_core.workflows import TaskSpec


class ReinforcementJob(TrainingJob):
    learning_rate: float = Field(default=5e-5, gt=0)
    steps: int = Field(default=150, ge=1)
    # Attempts at each case. They are compared with each other, so two is the least.
    attempts: int = Field(default=8, ge=2)
    cases_per_step: int = Field(default=4, ge=1)
    # Attempts per forward pass. Changes memory use, not the result.
    batch_size: int = Field(default=8, ge=1)
    max_reply_tokens: int = Field(default=200, ge=1)
    max_attempt_tokens: int = Field(default=3000, ge=1)
    max_turns: int = Field(default=10, ge=1)
    max_minutes: float = Field(default=110, gt=0)


def reinforce(
    job: ReinforcementJob,
    manifest: ModelManifest,
    folder: Path,
    spec: TaskSpec,
    simulator: Simulator,
    grader: Grader,
    cases: Sequence[Case],
    output: Path,
    reward: Callable[[CaseScore], float] = outcome_reward,
    watch: RewardWatch | None = None,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    if manifest.digest() != job.base:
        raise ContractError("wrong_base", "the job names another base model")
    rows = job.cases_per_step * job.attempts
    if rows % job.batch_size:
        raise ContractError("uneven_batches", f"{rows} attempts do not split by {job.batch_size}")
    watch = watch or RewardWatch()
    tokenizer = AutoTokenizer.from_pretrained(folder)
    codec = Codec(
        render=renderer(tokenizer),
        tokenize=lambda text: list(tokenizer.encode(text, add_special_tokens=False)),
        decode=lambda ids: str(tokenizer.decode(ids, skip_special_tokens=False)),
        parse=tool_call_parser(tokenizer),
        end_of_turn=tokenizer.eos_token,
    )
    task = spec.public_view()
    by_opening: dict[str, Case] = {}
    for case in cases:
        by_opening[opening_messages(task, case.inputs)[1]["content"]] = case
    if len(by_opening) != len(cases):
        raise ContractError("ambiguous_cases", "two cases open with the same message")

    def roll_out(prompts: list[Any], trainer: Any) -> dict[str, list[Any]]:
        def sample(asked: list[list[int]]) -> list[tuple[list[int], list[float]]]:
            generator = trainer.vllm_generation
            longest = generator.max_completion_length
            # TRL's limit covers a whole attempt. One reply gets its own.
            generator.max_completion_length = job.max_reply_tokens
            try:
                _, ids, logprobs, *_ = generator.generate(asked, None, num_generations=1)
            finally:
                generator.max_completion_length = longest
            return [
                (list(i), [float(p[0]) for p in lp]) for i, lp in zip(ids, logprobs, strict=True)
            ]

        chosen = [by_opening[prompt[1]["content"]] for prompt in prompts]
        step = trainer.state.global_step
        limits = Limits(max_steps=job.max_turns)
        rollouts = collect(spec, simulator, grader, chosen, sample, codec, step, limits)
        require_fresh(rollouts, trainer.state.global_step)
        rewards = [reward(rollout.score) for rollout in rollouts]
        latest = watch.add(rollouts, rewards)
        print(f"step {step}", {k: round(v, 3) for k, v in latest.items()}, flush=True)
        # An attempt over the limit is cut, and what was cut simply does not train.
        limit = job.max_attempt_tokens
        return {
            "prompt_ids": [r.prompt_ids for r in rollouts],
            "completion_ids": [r.completion_ids[:limit] for r in rollouts],
            "logprobs": [r.logprobs[:limit] for r in rollouts],
            "env_mask": [r.written[:limit] for r in rollouts],
            "verified_reward": rewards,
        }

    def given_reward(verified_reward: list[float], **_: Any) -> list[float]:
        return verified_reward

    trainer = GRPOTrainer(
        model=AutoModelForImageTextToText.from_pretrained(folder, dtype=manifest.precision),
        reward_funcs=given_reward,
        args=GRPOConfig(
            output_dir=str(output),
            max_steps=job.steps,
            per_device_train_batch_size=job.batch_size,
            gradient_accumulation_steps=rows // job.batch_size,
            num_generations=job.attempts,
            max_completion_length=job.max_attempt_tokens,
            learning_rate=job.learning_rate,
            warmup_steps=job.warmup_steps,
            lr_scheduler_type="cosine",
            seed=job.seed,
            bf16=True,
            gradient_checkpointing=True,
            temperature=1.0,
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=0.35,
            vllm_max_model_length=job.max_tokens + job.max_attempt_tokens,
            logging_steps=1,
            save_strategy="steps",
            save_steps=job.save_every,
            save_total_limit=1,
            report_to="none",
            disable_tqdm=True,
        ),
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(
            [{"prompt": opening_messages(task, case.inputs)} for case in cases]
        ),
        peft_config=LoraConfig(
            r=job.lora_rank, lora_alpha=job.lora_alpha, target_modules=LAYERS, bias="none"
        ),
        rollout_func=roll_out,
        callbacks=[time_limit(job.max_minutes * 60)],
    )
    trainable = [name for name, weight in trainer.model.named_parameters() if weight.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise ContractError("wrong_parameters", "only adapter weights may be trained")

    stopped = None
    try:
        trainer.train()
    except ContractError as problem:
        if problem.code != "reward_not_trusted":
            raise
        stopped = str(problem)
        print("stopped early:", stopped, flush=True)
    history = trainer.state.log_history
    trainer.save_model(str(output / "adapter"))
    return {
        "stopped": stopped,
        "steps": trainer.state.global_step,
        "planned_steps": trainer.state.max_steps,
        "watch": watch.history,
        "losses": {e["step"]: e["loss"] for e in history if "loss" in e},
        "trl": [{k: v for k, v in e.items() if "sampling" in k or "clip" in k} for e in history],
        "trained_layers": len(trainable) // 2,
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
    }
