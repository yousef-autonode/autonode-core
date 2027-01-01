"""One way in to every training method: the same inputs, the same kind of result."""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonode_core.contracts import Method
from autonode_core.environments import Case, Simulator
from autonode_core.errors import ContractError
from autonode_core.evaluation import Grader
from autonode_core.models.manifest import ModelManifest
from autonode_core.models.template import load_tokenizer, unfit
from autonode_core.training.demonstrations import Demonstration
from autonode_core.training.reinforce import ReinforcementJob, reinforce
from autonode_core.training.self_distill import SelfDistillationJob, decisions, self_distill
from autonode_core.training.sft import TrainingJob, encode_all, export, renderer, train
from autonode_core.training.workers import LocalWorker, Worker
from autonode_core.workflows import TaskSpec

JOBS: Mapping[Method, type[TrainingJob]] = {
    Method.SFT: TrainingJob,
    Method.DISTILLATION: TrainingJob,
    Method.SELF_DISTILLATION: SelfDistillationJob,
    Method.REINFORCEMENT: ReinforcementJob,
}


@dataclass(frozen=True)
class Lesson:
    """What a method learns from. Each uses its own part, and refuses to start without it."""

    # Verified attempts: an expert's, the teacher's, or the model's own with a correction in view.
    demonstrations: Sequence[Demonstration] = ()
    # The correction for each request, by the message that opens it. Only self-distillation.
    notes: Mapping[str, str] = field(default_factory=dict)
    # Requests to practise on. Only reinforcement learning, which also needs their right outcomes.
    cases: Sequence[Case] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "demonstrations": [vars(demo) for demo in self.demonstrations],
            "notes": dict(self.notes),
            "cases": [case.model_dump(mode="json") for case in self.cases],
        }

    @classmethod
    def from_json(cls, stored: Mapping[str, Any]) -> "Lesson":
        return cls(
            [Demonstration(**demo) for demo in stored["demonstrations"]],
            stored["notes"],
            [Case.model_validate(case) for case in stored["cases"]],
        )


def teach(
    method: Method,
    job: TrainingJob,
    lesson: Lesson,
    start: tuple[ModelManifest, Path],
    work: tuple[TaskSpec, Simulator, Grader],
    output: Path,
    workers: Sequence[Worker] = (),
) -> tuple[dict[str, Any], ModelManifest]:
    """Train start with this method and save the result in output/model.

    The seconds it reports cover everything, also loading and saving, so methods can be compared.
    workers are for reinforcement learning on a machine that cannot make its own attempts. Without
    a graphics card this process makes them, one at a time.
    """
    import torch

    if type(job) is not JOBS.get(method):
        raise ContractError("wrong_job", f"{type(job).__name__} does not describe {method}")
    began = time.monotonic()
    manifest, folder = start
    if problems := unfit(folder, manifest):
        raise ContractError("unfit_base", "; ".join(problems))
    if method is Method.REINFORCEMENT:
        assert isinstance(job, ReinforcementJob)
        if not lesson.cases:
            raise ContractError("empty_lesson", "no cases to practise on")
        if not workers and not torch.cuda.is_available():
            workers = [LocalWorker(folder, manifest, job.max_reply_tokens)]
        metrics = reinforce(job, manifest, folder, *work, lesson.cases, output, workers=workers)
    elif not lesson.demonstrations:
        raise ContractError("empty_lesson", "no verified attempts to learn from")
    elif method is Method.SELF_DISTILLATION:
        assert isinstance(job, SelfDistillationJob)
        render = renderer(load_tokenizer(folder, manifest))
        points = [
            point
            for demo in lesson.demonstrations
            for point in decisions(
                demo,
                lesson.notes[demo.messages[1]["content"]] if job.corrections else None,
                render,
            )
        ]
        metrics = self_distill(job, manifest, folder, points, output)
    else:
        examples = encode_all(folder, manifest, lesson.demonstrations, job.max_tokens)
        metrics = train(job, manifest, folder, examples, output)
    exported = export(manifest, folder, output / "adapter", output / "model")
    (output / "manifest.json").write_text(exported.model_dump_json(indent=2))
    return {**metrics, "seconds": round(time.monotonic() - began)}, exported
