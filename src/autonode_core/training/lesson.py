"""One way in to every training method: the same inputs, the same kind of result."""

import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonode_core import live
from autonode_core.agents.harness import Harness
from autonode_core.contracts import Method
from autonode_core.environments import Case, Simulator
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, Grader
from autonode_core.models.manifest import ModelManifest
from autonode_core.models.template import load_tokenizer, prints_call_names, unfit
from autonode_core.training import shown
from autonode_core.training.demonstrations import Demonstration
from autonode_core.training.prefer import PreferenceJob, prefer
from autonode_core.training.reinforce import ReinforcementJob, reinforce
from autonode_core.training.self_distill import SelfDistillationJob, decisions, self_distill
from autonode_core.training.sft import TrainingJob, encode_all, export, renderer, train
from autonode_core.training.shown import SOURCES
from autonode_core.training.token_distill import TokenDistillationJob, distill_tokens
from autonode_core.training.workers import LocalWorker, Worker
from autonode_core.workflows import TaskSpec

JOBS: Mapping[Method, type[TrainingJob]] = {
    Method.SFT: TrainingJob,
    Method.DISTILLATION: TrainingJob,
    Method.SELF_DISTILLATION: SelfDistillationJob,
    Method.REINFORCEMENT: ReinforcementJob,
    Method.EXPLAINED_CORRECTION: TrainingJob,
    Method.PREFERENCE: PreferenceJob,
    Method.TOKEN_DISTILLATION: TokenDistillationJob,
}


@dataclass(frozen=True)
class Lesson:
    """What a method learns from. Each uses its own part, and refuses to start without it."""

    # Verified attempts: an expert's, the teacher's, or the model's own with a correction in view.
    demonstrations: Sequence[Demonstration] = ()
    # The correction for each request, by the message that opens it. Only self-distillation.
    notes: Mapping[str, str] = field(default_factory=dict)
    # Requests with their right outcomes. Reinforcement learning practises on them, and expert
    # preference tries other choices there.
    cases: Sequence[Case] = ()
    # Tools that only look something up. Only expert preference.
    reads: Sequence[str] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "demonstrations": [vars(demo) for demo in self.demonstrations],
            "notes": dict(self.notes),
            "cases": [case.model_dump(mode="json") for case in self.cases],
            "reads": list(self.reads),
        }

    @classmethod
    def from_json(cls, stored: Mapping[str, Any]) -> "Lesson":
        return cls(
            [Demonstration(**demo) for demo in stored["demonstrations"]],
            stored["notes"],
            [Case.model_validate(case) for case in stored["cases"]],
            stored.get("reads", ()),
        )


def teach(
    method: Method,
    job: TrainingJob,
    lesson: Lesson,
    start: tuple[ModelManifest, Path],
    work: tuple[TaskSpec, Simulator, Grader],
    output: Path,
    workers: Sequence[Worker] = (),
    teacher: tuple[ModelManifest, Path] | None = None,
    harness: Harness | None = None,
    pay: Callable[[CaseScore], float | None] | None = None,
) -> tuple[dict[str, Any], ModelManifest]:
    """Train start with this method and save the result in output/model.

    The seconds it reports cover everything, also loading and saving, so methods can be compared.
    workers are for reinforcement learning on a machine that cannot make its own attempts. Without
    a graphics card this process makes them, one at a time. teacher is the stronger model, for
    learning from it word by word. harness is the agent that the model works for, if that is
    not Core's own. pay is what practice pays for a score, if the usual way does not fit the work.

    If there was nothing to learn, the result is start itself.
    """
    import torch

    if type(job) is not JOBS.get(method):
        raise ContractError("wrong_job", f"{type(job).__name__} does not describe {method}")
    began = time.monotonic()
    demos = lesson.demonstrations
    live.about(
        method=method,
        examples=len(demos) or len(lesson.cases),
        settings=job.model_dump(mode="json"),
        taught_by=SOURCES.get(method),
    )
    manifest, folder = start
    if problems := unfit(folder, manifest):
        raise ContractError("unfit_base", "; ".join(problems))
    if harness is not None and prints_call_names(load_tokenizer(folder, manifest)):
        raise ContractError(
            "unfit_base", "its template prints the names of calls, which an agent makes up anew"
        )
    if method is Method.REINFORCEMENT:
        assert isinstance(job, ReinforcementJob)
        if not lesson.cases:
            raise ContractError("empty_lesson", "no cases to practise on")
        if not workers and not torch.cuda.is_available():
            workers = [LocalWorker(folder, manifest, job.max_reply_tokens)]
        practised = job, manifest, folder, *work, lesson.cases, output
        metrics = reinforce(*practised, reward=pay, workers=workers, harness=harness)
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
                lesson.notes[demo.opening] if job.corrections else None,
                render,
            )
        ]
        metrics = self_distill(
            job, manifest, folder, points, output, shown.points(demos, lesson.notes)
        )
    elif method is Method.TOKEN_DISTILLATION:
        assert isinstance(job, TokenDistillationJob)
        if teacher is None:
            raise ContractError("no_teacher", "there is no teacher on this machine")
        render = renderer(load_tokenizer(folder, manifest))
        points = [p for demo in lesson.demonstrations for p in decisions(demo, None, render)]
        metrics = distill_tokens(job, start, teacher, points, output, shown.points(demos, {}))
    elif method is Method.PREFERENCE:
        assert isinstance(job, PreferenceJob)
        about = lesson.demonstrations, work, lesson.cases, frozenset(lesson.reads), output
        found = prefer(job, manifest, folder, *about, worker=next(iter(workers), None))
        if found is None:
            return _as_it_was(start, output, round(time.monotonic() - began))
        metrics = found
    else:
        examples = encode_all(folder, manifest, lesson.demonstrations, job.max_tokens)
        metrics = train(job, manifest, folder, examples, output, shown=shown.examples(demos))
    exported = export(manifest, folder, output / "adapter", output / "model")
    (output / "manifest.json").write_text(exported.model_dump_json(indent=2))
    return {**metrics, "seconds": round(time.monotonic() - began)}, exported


def _as_it_was(
    start: tuple[ModelManifest, Path], output: Path, seconds: int
) -> tuple[dict[str, Any], ModelManifest]:
    manifest, folder = start
    shutil.copytree(folder, output / "model", dirs_exist_ok=True)
    (output / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return {"nothing_to_learn": True, "seconds": seconds}, manifest
