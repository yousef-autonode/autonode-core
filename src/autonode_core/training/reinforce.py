"""Reinforcement learning with GRPO: attempts at the same case are compared with each other.

TRL computes the update. The attempts, the text format, the grading and the stopping rules are
this project's own, so training sees what serving would. Runs on a GPU worker.
"""

import json
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from autonode_core import live
from autonode_core.agents.harness import Harness
from autonode_core.environments import Case, Limits, Simulator
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, Grader
from autonode_core.models.agent import opening_messages
from autonode_core.models.manifest import ModelManifest, load_weights
from autonode_core.models.template import load_tokenizer
from autonode_core.models.vllm import tool_call_parser
from autonode_core.rubrics import require_action_check, require_asked, require_trusted
from autonode_core.training import shown
from autonode_core.training.practice import (
    Practice,
    TaskChoice,
    load_groups,
    save_groups,
    write_whole,
)
from autonode_core.training.rollouts import (
    OUTCOME_PAID,
    POINTS_PAID,
    Codec,
    RewardWatch,
    Rollout,
    by_task,
    collect,
    grouped,
    note_marks,
    outcome_reward,
    require_fresh,
    rubric_reward,
    without_open,
)
from autonode_core.training.sft import TrainingJob, adapter_config, renderer, time_limit
from autonode_core.training.workers import Worker, Workers, require_parity
from autonode_core.workflows import TaskSpec

# With points for content, replies this many times as long are padding.
MAX_GROWTH = 2.0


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
    # Whether one reply may ask for several tools.
    several_calls: bool = False
    max_minutes: float = Field(default=110, gt=0)
    # With separate workers, how many steps old the model that practises may be.
    max_lag: int = Field(default=0, ge=0)
    # Practise mostly what the model sometimes solves. None takes every task in turn.
    choice: TaskChoice | None = TaskChoice()


def reinforce(
    job: ReinforcementJob,
    manifest: ModelManifest,
    folder: Path,
    spec: TaskSpec,
    simulator: Simulator,
    grader: Grader,
    cases: Sequence[Case],
    output: Path,
    reward: Callable[[CaseScore], float | None] | None = None,
    watch: RewardWatch | None = None,
    workers: Sequence[Worker] = (),
    stop_after: int | None = None,
    harness: Harness | None = None,
) -> dict[str, Any]:
    """Continues from the newest checkpoint in output if there is one.

    grader has to be the training judge, never the one that judges tests and releases. Without a
    reward of its own, work with rubrics is paid by points and other work by its outcome.

    With workers, they make the attempts and this machine only trains. stop_after ends the run
    early, as losing the machine would.
    """
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    if manifest.digest() != job.base:
        raise ContractError("wrong_base", "the job names another base model")
    rows = job.cases_per_step * job.attempts
    if rows % job.batch_size:
        raise ContractError("uneven_batches", f"{rows} attempts do not split by {job.batch_size}")
    by_rubric = any(case.rubric for case in cases)
    if by_rubric:
        require_trusted(grader, spec, "training")
        require_asked(spec, [case.rubric for case in cases])
        require_action_check(spec, grader)
        if drafted := [c.case_id for c in cases if c.rubric is None or c.rubric.drafted_by]:
            raise ContractError("untrainable_rubric", f"none, or a model wrote it: {drafted[0]}")
    pay = reward or (rubric_reward if by_rubric else outcome_reward)
    watch = watch or RewardWatch(max_growth=MAX_GROWTH if by_rubric else None)
    tokenizer = load_tokenizer(folder, manifest)
    codec = Codec(
        render=renderer(tokenizer),
        tokenize=lambda text: list(tokenizer.encode(text, add_special_tokens=False)),
        decode=lambda ids: str(tokenizer.decode(ids, skip_special_tokens=False)),
        parse=tool_call_parser(tokenizer, manifest.tool_format),
        end_of_turn=tokenizer.eos_token,
        longest=job.max_tokens + job.max_attempt_tokens - job.max_reply_tokens,
    )
    task = spec.public_view()
    by_opening: dict[str, Case] = {}
    for case in cases:
        by_opening[opening_messages(task, case.inputs)[1]["content"]] = case
    if len(by_opening) != len(cases):
        raise ContractError("ambiguous_cases", "two cases open with the same message")

    live.about(
        environment={
            "simulator": type(simulator).__name__,
            "revision": simulator.revision,
            "tools": [{"name": tool.name, "about": tool.description} for tool in spec.tools],
            "most_steps": job.max_turns,
            "reward": "one of its own" if reward else POINTS_PAID if by_rubric else OUTCOME_PAID,
            "judge": grader.version,
            "agent": harness.version if harness else None,
        }
    )
    practice = Practice(cases, job.choice, job.seed)
    helpers = Workers(workers, job.max_lag) if workers else None
    differences: list[float] = []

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

        def adapter() -> dict[str, bytes]:
            with tempfile.TemporaryDirectory() as place:
                trainer.save_model(place)
                kept = ("adapter_config.json", "adapter_model.safetensors")
                return {name: Path(place, name).read_bytes() for name in kept}

        now = step = trainer.state.global_step
        if job.choice is None:
            chosen = [by_opening[prompt[1]["content"]] for prompt in prompts]
        else:
            # The trainer only needs to get back the tokens, not to know whose they are.
            tasks = practice.pick(now, len(prompts) // job.attempts)
            chosen = [case for case in tasks for _ in range(job.attempts)]
        if helpers is not None:
            step = helpers.keep_up(now, adapter)
        ask = helpers.sample if helpers is not None else sample
        limits = Limits(max_steps=job.max_turns)
        how: dict[str, Any] = {"harness": harness, "several_calls": job.several_calls}
        rollouts = collect(spec, simulator, grader, chosen, ask, codec, step, limits, **how)
        require_fresh(rollouts, now, job.max_lag)
        if helpers is not None and step == now and not differences:
            # Once is enough: the workers' model, template and precision never change.
            theirs, ours = _both_scores(trainer, rollouts[: job.batch_size])
            differences.append(require_parity(theirs, ours))
            print(f"workers differ by {differences[0]:.4f} per token", flush=True)
        earned = [pay(rollout.score) for rollout in rollouts]
        rewards = without_open(rollouts, earned)
        note_marks(output / "marks.jsonl", now, rollouts, rewards, job.attempts)
        practice.add(grouped(grader, rollouts, earned, job.attempts, now, practice.checked()))
        save_groups(groups, practice.groups)
        before = len(watch.history)
        try:
            latest = watch.add(rollouts, rewards, practice.groups, job.choice is not None)
        finally:
            # Also the step that made the watch stop. The trainer counts a step once it is done.
            ends = by_task(rollouts, earned, job.attempts)
            numbers = watch.history[before] if len(watch.history) > before else {}
            live.point(now + 1, numbers, tasks=ends, watch=watch.readings)
            if live.watched():
                about = chosen, rollouts, earned, ends, job.attempts
                live.lesson(now + 1, "tasks", shown.tasks(*about))
        write_whole(notes, json.dumps(watch.history))
        print(f"step {now}", {k: round(v, 3) for k, v in latest.items()}, flush=True)
        # The best and the worst attempt at the first task.
        same = sorted(range(min(job.attempts, len(rollouts))), key=lambda n: rewards[n])
        for number in dict.fromkeys((same[-1], same[0])):
            one = rollouts[number]
            facts = {"step": now + 1, "reward": rewards[number]}
            live.answer(chosen[number].inputs, one.receipt, one.score, **facts)
        # An attempt over the limit is cut, and what was cut simply does not train.
        limit = job.max_attempt_tokens
        cut = sum(len(r.completion_ids) > limit for r in rollouts)
        if cut:
            print(f"{cut} of {len(rollouts)} attempts were longer than {limit} tokens", flush=True)
        return {
            "prompt_ids": [r.prompt_ids for r in rollouts],
            "completion_ids": [r.completion_ids[:limit] for r in rollouts],
            "logprobs": [r.logprobs[:limit] for r in rollouts],
            "env_mask": [r.written[:limit] for r in rollouts],
            "verified_reward": rewards,
        }

    def given_reward(verified_reward: list[float], **_: Any) -> list[float]:
        return verified_reward

    class StopEarly(TrainerCallback):  # type: ignore[misc]
        def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
            if state.global_step == stop_after:
                control.should_save = control.should_training_stop = True

    output.mkdir(parents=True, exist_ok=True)
    notes, groups = output / "watch.json", output / "groups.json"
    checkpoint = get_last_checkpoint(str(output))
    if checkpoint is not None:
        # One entry per step. Those after the checkpoint are done again.
        done = int(checkpoint.rsplit("-", 1)[1])
        watch.history = json.loads(notes.read_text())[:done]
        practice.add(load_groups(groups, done))
    model = load_weights(manifest, folder)
    trainer = GRPOTrainer(
        model=model,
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
            bf16=torch.cuda.is_available(),
            gradient_checkpointing=True,
            temperature=1.0,
            use_vllm=helpers is None,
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
        peft_config=adapter_config(job, manifest, model),
        rollout_func=roll_out,
        callbacks=[StopEarly(), time_limit(job.max_minutes * 60)],
    )
    trainable = [name for name, weight in trainer.model.named_parameters() if weight.requires_grad]
    if not trainable or any("lora_" not in name for name in trainable):
        raise ContractError("wrong_parameters", "only adapter weights may be trained")

    stopped = None
    try:
        trainer.train(resume_from_checkpoint=checkpoint)
    except ContractError as problem:
        if problem.code not in ("reward_not_trusted", "no_tasks"):
            raise
        stopped = str(problem)
        print("stopped early:", stopped, flush=True)
        live.about(stopped=stopped)
    history = trainer.state.log_history
    trainer.save_model(str(output / "adapter"))
    return {
        "stopped": stopped,
        "steps": trainer.state.global_step,
        "planned_steps": trainer.state.max_steps,
        "resumed_from": checkpoint,
        "watch": watch.history,
        "practice": practice.report(),
        "workers": vars(helpers.stats) | {"difference": differences} if helpers else None,
        "losses": {e["step"]: e["loss"] for e in history if "loss" in e},
        "trl": [{k: v for k, v in e.items() if "sampling" in k or "clip" in k} for e in history],
        "trained_layers": len(trainable) // 2,
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)
        if torch.cuda.is_available()
        else None,
    }


def _both_scores(
    trainer: Any, rollouts: Sequence[Rollout]
) -> tuple[list[list[float]], list[list[float]]]:
    """The log probabilities of what the model wrote, as the workers and as the trainer see them."""
    import torch

    model = trainer.accelerator.unwrap_model(trainer.model)
    theirs, ours = [], []
    with torch.no_grad(), trainer.accelerator.autocast():
        for rollout in rollouts:
            ids = torch.tensor([rollout.prompt_ids + rollout.completion_ids], device=model.device)
            start = len(rollout.prompt_ids)
            logits = model(input_ids=ids, use_cache=False).logits[0, start - 1 : -1].float()
            scored = logits.log_softmax(-1).gather(1, ids[0, start:, None])[:, 0].tolist()
            by_model = [i for i, wrote in enumerate(rollout.written) if wrote]
            theirs.append([rollout.logprobs[i] for i in by_model])
            ours.append([scored[i] for i in by_model])
    return theirs, ours
