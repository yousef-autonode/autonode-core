"""What the loop asks of the machines with a GPU, and what those machines do with it."""

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from autonode_core import progress
from autonode_core.agents.harness import opening as opening
from autonode_core.continual.remote import Call, Permit
from autonode_core.contracts import Method
from autonode_core.contracts.base import Contract
from autonode_core.environments import Case, Receipt
from autonode_core.errors import ContractError
from autonode_core.loop.workflow import Workflow
from autonode_core.models import (
    ALONE,
    Decoding,
    Engine,
    ModelManifest,
    run_cases,
)
from autonode_core.models.engine import Message
from autonode_core.models.exact import Shown
from autonode_core.selection import Repair
from autonode_core.training import (
    Corrected,
    Instructed,
    Lesson,
    TrainingJob,
    saved_attempts,
    teacher_attempts,
)

# About 500 replies, so the slowest twentieth is about 25 of them.
TIMED = 100


class Asked(Contract):
    """Attempts wanted from a model, and everything that decides how they turn out."""

    work: str
    model: str
    # Each case with the first settings, then only the failed ones with the next.
    decodings: tuple[Decoding, ...]
    cases: tuple[Case, ...]
    # What this model is told besides the task. No other model ever sees any of it.
    instructions: str = ""
    notes: dict[str, str] | None = None
    # Another version of the workflow's own instructions.
    repair: Repair | None = None
    # Every case with each of the settings, one round after the other, instead of only the failed.
    each: bool = False
    # Whether the tools give the workflow's checked replies.
    checked: bool = False

    def answer(
        self, workflow: Workflow, engine: Engine, folder: Path, saved: Callable[[], None]
    ) -> dict[str, Any]:
        """Runs on the worker. folder keeps what is done, for when it is cut off."""
        told: Engine = engine
        if self.instructions:
            told = Instructed(told, self.instructions)
        if self.notes is not None:
            told = Corrected(told, self.notes)
        spec = self.repair.apply(workflow.spec) if self.repair else workflow.spec

        simulator = workflow.checked if self.checked else workflow.simulator
        if simulator is None:
            raise ContractError("nothing_checked", f"{self.work} has no checked tool replies")
        receipts: list[Receipt] = []
        right: list[int] = []
        rounds = [(one,) for one in self.decodings] if self.each else [self.decodings]
        for number, settings in enumerate(rounds):

            def attempt(
                cases: Sequence[Case], settings: tuple[Decoding, ...] = settings
            ) -> tuple[list[Receipt], list[int]]:
                work = spec, simulator, workflow.reward
                how = 32, workflow.harness, workflow.limits
                return teacher_attempts(*work, cases, told, settings, *how)

            place = folder / self.digest()[7:19]
            if self.each:
                place /= str(number)
            made, won = saved_attempts(place, self.cases, attempt, saved)
            receipts += made
            right += won
        return {"receipts": [receipt.model_dump_json() for receipt in receipts], "right": right}


class Questions(Contract):
    """Plain questions to a model, such as for advice on failed attempts."""

    model: str
    asked: tuple[tuple[tuple[Message, ...], Decoding], ...]

    def answer(self, engine: Engine) -> list[dict[str, Any]]:
        """Runs on the worker."""
        return [
            vars(engine.generate(list(messages), [], decoding)) for messages, decoding in self.asked
        ]


# The cases of each set, by the name of the set.
Sets = Mapping[str, Sequence[Case]]


def measure_sets(
    workflow: Workflow,
    engine: Engine,
    sets: Sets,
    timed: int = TIMED,
    notes: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Runs on the worker. For each set the receipts, and how slow the slowest twentieth is.

    notes is what the model would find in its memory, by the message that opens the request."""
    if notes is not None:
        engine = Corrected(engine, notes)
    counts = [len(cases) for cases in sets.values()]
    progress.expect(sum(count + ALONE * min(count, timed) for count in counts))
    found, decoding = {}, workflow.decoding
    for name, cases in sets.items():
        work = workflow.spec, workflow.simulator
        limits, harness = workflow.limits, workflow.harness
        run = run_cases(*work, cases, engine, decoding, limits, harness=harness)
        # One at a time, because replies are slower while many share the GPU.
        alone = run_cases(*work, cases[:timed], engine, decoding, limits, 1, harness)
        receipts = [receipt.model_dump_json() for receipt in run.receipts]
        found[name] = {"receipts": receipts, "ms": alone.latency_ms(0.95)}
    return found


UNTRAINED = "untrained"


def untrained_name(base: ModelManifest) -> str:
    """What a base is called that a deployment changed to later. Its first one is UNTRAINED."""
    return f"{UNTRAINED}-{base.digest()[7:19]}"


def which_base(name: str, bases: Sequence[ModelManifest]) -> ModelManifest:
    """The untrained model a deployment means, given its bases, the first one first."""
    found = {untrained_name(base): base for base in bases} | {UNTRAINED: bases[0]}
    if name not in found:
        raise ContractError("unknown_model", name)
    return found[name]


class Platform(Protocol):
    """Starts jobs that need a GPU. Each key must lead to one job only.

    Models go by name, and work by the name that finds the Workflow on the worker. wait raises
    JobFailed when the job itself went wrong. Any other error means that nobody knows, so the step
    is tried again.
    """

    # A stronger model that may be asked, or None.
    teacher: str | None
    # Which model that is, if a job that trains may also load it.
    teacher_model: ModelManifest | None

    def teach(
        self,
        key: str,
        name: str,
        work: str,
        method: Method,
        job: TrainingJob,
        lesson: Lesson,
        start: str,
    ) -> Call:
        """Trains start and keeps the result as name. Gives the metrics, with the seconds of
        everything it did, and the new model's manifest as JSON."""
        ...

    def attempt(self, key: str, asked: Asked) -> Call:
        """Gives what Asked.answer gives, and the seconds it took."""
        ...

    def question(self, key: str, questions: Questions) -> Call:
        """Gives what Questions.answer gives."""
        ...

    def measure(
        self, key: str, work: str, model: str, sets: Sets, notes: Mapping[str, str] | None = None
    ) -> Call:
        """Gives what measure_sets gives."""
        ...

    def attach(self, call_id: str) -> Call: ...

    def wait(self, call: Call, permit: Permit) -> Any:
        """Must ask the permit now and then. When it has ended, cancel the job and raise Stopped."""
        ...

    def engine(self, model: str) -> Engine: ...

    def shown(self, model: str) -> Shown | None:
        """What training shows this model for a conversation, to compare live work with. None if
        that can only be told where the model runs, which then has to compare it itself."""
        ...


def pause(seconds: float) -> Callable[[], None]:
    return lambda: time.sleep(seconds)
