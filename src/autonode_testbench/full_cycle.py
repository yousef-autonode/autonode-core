"""The whole learning cycle on simulated work: notice, train, choose, test, release, roll back.

Everything decided here is decided by the engine. A Platform supplies what needs a GPU: training,
attempts, measuring and serving. The tests use one with scripted models, jobs/full_cycle.py a real
one. The kind of work comes from workplace.py.
"""

import json
import random
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from autonode_core.capture import Recorder, reconstruct
from autonode_core.continual import (
    AutonomyPolicy,
    Curated,
    Cycle,
    Diagnosed,
    Frozen,
    Guard,
    JobBook,
    JobFailed,
    Journal,
    ObservationPolicy,
    Pace,
    Reading,
    Released,
    Selected,
    Tested,
    TriggerPolicy,
    detect,
    observe,
    roll_out,
    run_cycle,
)
from autonode_core.continual.remote import Call
from autonode_core.contracts import (
    DatasetVersion,
    Evaluation,
    Method,
    Outcome,
    Provenance,
    Release,
    ReleaseDecision,
    Selection,
    Split,
    Task,
    Trial,
    TrialStatus,
)
from autonode_core.contracts.base import Contract, digest_of
from autonode_core.data import near_key
from autonode_core.environments import Case, Receipt, run_attempt, verify_simulator
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, compare, grade_all, judge, retained
from autonode_core.models import Decoding, Engine, ModelAgent, ModelManifest, run_cases
from autonode_core.policy import AcceptancePolicy, AccessPolicy, Use
from autonode_core.release import (
    Bundle,
    Rollout,
    RolloutPolicy,
    Served,
    Shadow,
    ShadowPolicy,
    in_use,
)
from autonode_core.selection import (
    CorrectionEvidence,
    Decision,
    DiagnosisPolicy,
    EnvironmentEvidence,
    Failure,
    NextStep,
    Past,
    Range,
    Recipe,
    Supervision,
    TeacherEvidence,
    TrialFailed,
    TrialPolicy,
    TrialResult,
    TuningPolicy,
    diagnose,
    eligible,
    order_by_experience,
    select,
    tune,
)
from autonode_core.store import Ledger, Session
from autonode_core.training import (
    JOBS,
    Corrected,
    Demonstration,
    Instructed,
    Lesson,
    TrainingJob,
    saved_attempts,
    teacher_attempts,
)
from autonode_testbench.family import Family
from autonode_testbench.practice import make_demonstrations, notes_for
from autonode_testbench.workplace import WORKPLACES

SOURCE = Provenance(source="simulator", producer="workplace")
START = datetime(2027, 1, 1, tzinfo=UTC)
PERIOD = timedelta(days=1)
PERIODS = 2

OBSERVATION = ObservationPolicy(
    origin=START,
    period_seconds=PERIOD.total_seconds(),
    outcome_sources=frozenset({"simulator"}),
    task_sources=frozenset({"simulator"}),
)
TRIGGER = TriggerPolicy(
    reference_miss_rate=0.05,
    minimum_rise=0.05,
    sustained=PERIODS,
    minimum_matured=50,
    minimum_coverage=0.9,
    maximum_incomplete=0.05,
    maximum_untrusted=0.05,
)
# What an attempt shows, besides the request.
ATTEMPT_FIELDS = (
    "event.tool_call.tool_name",
    "event.tool_call.tool_args",
    "event.tool_result.status",
    "event.tool_result.result",
    "event.model_response.text",
)
# What tuning looks through, for every method alike.
SETTINGS = {"learning_rate": Range(low=1e-5, high=3e-4, log=True)}
TRAINING_SHARE = 0.85
DIAGNOSIS = DiagnosisPolicy(minimum_failures=20, maximum_outside_share=0.3, enough_repaired=0.9)


@dataclass(frozen=True)
class Scale:
    """How much of everything. The tests use far less than a real run."""

    cases_per_period: int = 150
    # Every method learns from the same requests: these and the live ones.
    practice: int = 1200
    # Of those, how many show whether the teacher and the corrections help.
    qualify: int = 200
    # At full effort. Reinforcement learning is measured in steps, the others in requests.
    reinforcement_steps: int = 150
    # Fewer cases in every set, or None for all of them.
    measured: int | None = None
    # Copied to a candidate before it handles anything itself.
    shadowed: int = 100
    traffic: int = 100
    minimum_outcomes: int = 300
    # Half goes to each model. Replies were timed one by one, so a crowd would look like slowness.
    parallel: int = 4


class Asked(Contract):
    """Attempts wanted from a model, and everything that decides how they turn out."""

    work: str
    model: str
    # Each case with the first settings, then only the failed ones with the next.
    decodings: tuple[Decoding, ...]
    cases: tuple[Case, ...]
    # What this model is told besides the task. No other model ever sees either.
    instructions: str = ""
    notes: dict[str, str] | None = None

    def answer(self, engine: Engine, folder: Path, saved: Callable[[], None]) -> dict[str, Any]:
        """Runs on the worker. folder keeps what is done, for when it is cut off."""
        family = WORKPLACES[self.work].family
        told: Engine = engine
        if self.instructions:
            told = Instructed(told, self.instructions)
        if self.notes is not None:
            told = Corrected(told, self.notes)

        def attempt(cases: Sequence[Case]) -> tuple[list[Receipt], list[int]]:
            work = family.spec(), family.simulator(), family.grader()
            return teacher_attempts(*work, cases, told, self.decodings)

        place = folder / self.digest()[7:19]
        receipts, right = saved_attempts(place, self.cases, attempt, saved)
        return {"receipts": [receipt.model_dump_json() for receipt in receipts], "right": right}


class Platform(Protocol):
    """Starts jobs that need a GPU. Each key must lead to one job only.

    Models go by name. wait raises JobFailed when the job itself went wrong. Any other error means
    that nobody knows, so the step is tried again.
    """

    # A stronger model that may be asked, or None.
    teacher: str | None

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

    def measure(
        self, key: str, work: str, model: str, sets: tuple[str, ...], count: int | None
    ) -> Call:
        """Gives {set: {"receipts": [...], "ms": slowest twentieth}}."""
        ...

    def attach(self, call_id: str) -> Call: ...

    def wait(self, call: Call) -> Any: ...

    def engine(self, model: str) -> Engine: ...


UNTRAINED = "untrained"


@dataclass(frozen=True)
class Files:
    """Everything that must survive a crash of this process."""

    folder: Path

    def journal(self) -> Journal:
        return Journal(self.folder / "journal.sqlite", clock=self.clock)

    def clock(self) -> float:
        """The helpdesk's own calendar, so a day need not take a day."""
        return self.now().timestamp()

    def now(self) -> datetime:
        path = self.folder / "day"
        return START + PERIOD * (int(path.read_text()) if path.exists() else 0)

    def next_day(self) -> None:
        self.folder.joinpath("day").write_text(str((self.now() - START) // PERIOD + 1))


class Desk:
    """One place of work whose model looks after itself. After a crash, a new one carries on."""

    def __init__(
        self,
        files: Files,
        platform: Platform,
        access: AccessPolicy,
        acceptance: AcceptancePolicy,
        base: ModelManifest,
        environment: dict[str, str],
        workflow: str = "helpdesk",
        scale: Scale | None = None,
        work: str = "helpdesk",
    ) -> None:
        """workflow names this place of work, work the kind of work it does."""
        self.files, self.platform, self.workflow = files, platform, workflow
        self.work_name, self.place = work, WORKPLACES[work]
        self.access, self.acceptance = access, acceptance
        self.base, self.environment = base, environment
        self.scale = scale or Scale()
        self.ledger = Ledger(files.folder / f"{workflow}.sqlite")
        self.journal = files.journal()
        self.book = JobBook(files.folder / "jobs.sqlite")
        self.spec = self.place.family.spec()
        self._lock = threading.Lock()
        self.original = self.bundle(base, None).digest()
        self._models = files.folder / "models.json"
        if not self._models.exists():
            self._models.write_text("{}")
            self.know(UNTRAINED, base)
        self.served: list[Served] = []

    def session(self, role: str) -> Session:
        who = next(i for i in self.access.identities if i.role == role)
        return self.ledger.session(self.access, who)

    # Which model is which. Bundles are named by digest, folders by name.

    def know(self, name: str, manifest: ModelManifest) -> None:
        with self._lock:
            known = json.loads(self._models.read_text())
            known[manifest.digest()] = [name, manifest.model_dump_json()]
            self._models.write_text(json.dumps(known))

    def model(self, digest: str) -> tuple[str, ModelManifest]:
        name, manifest = json.loads(self._models.read_text())[digest]
        return name, ModelManifest.model_validate_json(manifest)

    def bundle(self, model: ModelManifest, evaluation_id: str | None) -> Bundle:
        return Bundle(
            scope_id=self.spec.scope_id,
            model=model,
            task_spec_digest=self.spec.digest(),
            decoding=Decoding(),
            environment=self.environment,
            evaluation_id=evaluation_id,
        )

    def find_bundle(self, digest: str) -> Bundle:
        return next(bundle for bundle in self.bundles() if bundle.digest() == digest)

    def bundles(self) -> list[Bundle]:
        """Rebuilt from what is on record."""
        evaluations = self.session("evaluator").all(Evaluation)
        known = json.loads(self._models.read_text())
        return [self.bundle(self.base, None)] + [
            self.bundle(self.model(e.model)[1], e.record_id)
            for e in evaluations
            if e.model in known
        ]

    def engine_of(self, bundle: Bundle) -> Engine:
        return self.platform.engine(self.model(bundle.model.digest())[0])

    # Ordinary work

    def work(self, seed: int, handle: Callable[[Case], Engine]) -> None:
        """One period of requests, recorded as they are handled and judged by the workplace."""
        family = self.place.family
        cases = self.place.live(seed, self.scale.cases_per_period)
        reader, now = self.session("reader"), self.files.now()
        # After a crash halfway, what was begun stays as it is and the rest is done.
        begun = {task.record_id for task in reader.all(Task)}

        def one(case: Case) -> None:
            name = f"task-{case.case_id.split('/')[0]}"
            if name in begun:
                return
            task = Task(
                record_id=name,
                scope_id=self.spec.scope_id,
                provenance=SOURCE,
                task_family=self.spec.task_family,
                spec_version=self.spec.version,
                source_ref=case.case_id,
                inputs=case.inputs,
                decision_at=now,
                outcome_due_at=now + timedelta(seconds=self.spec.outcome_due_seconds),
            )
            reader.append(task)
            recorder = Recorder(reader, task.record_id, f"{task.record_id}.1", SOURCE)
            agent = ModelAgent(handle(case), Decoding())
            result = run_attempt(self.spec, family.simulator(), case, agent, listener=recorder)
            recorder.end(result.status)
            recorder.flush()
            # The workplace's own log, which knows what the systems looked like before and after.
            line = {"state": case.initial_state, "receipt": result.receipt.model_dump_json()}
            with self._lock, self._log.open("a") as log:
                log.write(json.dumps(line) + "\n")
            [score] = grade_all(family.grader(), [result.receipt])
            reader.append(
                Outcome(
                    scope_id=self.spec.scope_id,
                    provenance=SOURCE,
                    task_id=task.record_id,
                    success=score.success and not score.errors,
                    observed_at=now,
                )
            )

        with ThreadPoolExecutor(self.scale.parallel) as pool:
            list(pool.map(one, cases))
        self.files.next_day()

    def live(self, seeds: Sequence[int]) -> None:
        engine = self.engine_of(self.find_bundle(self.in_use()))
        for seed in seeds:
            self.work(seed, lambda case: engine)

    @property
    def _log(self) -> Path:
        return self.files.folder / f"{self.workflow}-live.jsonl"

    def recordings(self) -> list[tuple[dict[str, Any], Receipt]]:
        lines = map(json.loads, self._log.read_text().splitlines())
        return [(line["state"], Receipt.model_validate_json(line["receipt"])) for line in lines]

    def seen(self, cutoff: int | None = None) -> list[tuple[Task, Outcome, Case]]:
        """Live requests that may be learned from: complete, judged by then and not withdrawn."""
        reader, found = self.session("reader"), []
        for task in reader.all(Task):
            if task.provenance != SOURCE or task.task_family != self.spec.task_family:
                continue
            record = reconstruct(reader, task.record_id, cutoff=cutoff)
            if record.trainable and record.outcome is not None:
                found.append((task, record.outcome))
        seeds = {int(task.source_ref[1:].split("-")[0]) for task, _ in found}
        cases = {
            case.case_id: case
            for seed in seeds
            for case in self.place.live(seed, self.scale.cases_per_period)
        }
        return [(task, outcome, cases[task.source_ref]) for task, outcome in found]

    def in_use(self) -> str:
        return in_use(self.session("releaser"), self.original)

    def look(self) -> Reading:
        """Does recent work show a lasting problem?"""
        specs = {self.spec.version: self.spec.digest()}
        reader = self.session("reader")
        windows = observe(reader, self.files.now(), OBSERVATION, specs, lambda task: "all")
        return detect(windows, self.spec.digest(), TRIGGER)

    # Cycles

    def policies(self) -> dict[str, str]:
        return {
            "access": self.access.digest(),
            "acceptance": self.acceptance.digest(),
            "task": self.spec.digest(),
        }

    def freeze(self, trigger: str) -> Frozen:
        """The same evidence always gives the same cycle, also after a restart."""
        reader = self.session("reader")
        outcomes = sum(o.provenance == SOURCE for o in reader.all(Outcome))
        return Frozen(
            workflow=self.workflow,
            parent=self.in_use(),
            cutoff=reader.position(),
            outcomes=outcomes,
            trigger=trigger,
            policies=self.policies(),
        )

    def run(self, frozen: Frozen, steps: "Steps", holdouts: tuple[str, ...]) -> Cycle:
        policy = AutonomyPolicy(
            workflow=self.workflow,
            pace=Pace(minimum_seconds_between=PERIOD.total_seconds(), minimum_new_outcomes=50),
            maximum_compute=steps.maximum_compute,
            holdouts=holdouts,
            approved_by=self.acceptance.approved_by or "nobody",
        )
        return run_cycle(self.journal, frozen, steps, policy, self.acceptance)

    # Measuring

    def measured(self, model: str, sets: tuple[str, ...]) -> tuple[list[CaseScore], float]:
        """Scored here, from the receipts alone. Each model does each set once."""
        key = f"measure/{self.work_name}/{model}/{'+'.join(sets)}"
        found = self.book.result(
            key,
            lambda: self.platform.measure(key, self.work_name, model, sets, self.scale.measured),
            self.platform.attach,
            self.platform.wait,
        )
        receipts = [
            Receipt.model_validate_json(line) for name in sets for line in found[name]["receipts"]
        ]
        slowest = max(found[name]["ms"] for name in sets)
        return grade_all(self.place.family.grader(), receipts), slowest

    def ask(self, asked: Asked) -> tuple[list[Receipt], float]:
        """A model's attempts, and the seconds they took."""
        key = f"attempt/{asked.model}/{asked.digest()[7:19]}"
        found = self.book.result(
            key,
            lambda: self.platform.attempt(key, asked),
            self.platform.attach,
            self.platform.wait,
        )
        receipts = [Receipt.model_validate_json(line) for line in found["receipts"]]
        return receipts, float(found["seconds"])

    def close(self) -> None:
        self.ledger.close()
        self.journal.close()
        self.book.close()


@dataclass(frozen=True)
class Material:
    """What one cycle learns from. Every method gets the same requests."""

    dataset_id: str
    # In a fixed random order, so that a share of them is as varied as the whole.
    cases: tuple[Case, ...]
    # The expert's answers, by the message that opens the request.
    answers: dict[str, Demonstration]
    # The live task that a case was first seen as.
    origins: dict[str, str]

    def share(self, effort: float) -> tuple[Case, ...]:
        return self.cases[: max(1, round(effort * len(self.cases)))]


class Steps:
    """What a cycle does at the workplace. It holds nothing that a restart may lose."""

    # One for each method and a sequence, all with the methods' own settings. A method with more
    # versions than the others would have more chances to be lucky.
    recipes: tuple[Recipe, ...] = (
        Recipe(name="supervised", stages=(Method.SFT,)),
        Recipe(name="teacher", stages=(Method.DISTILLATION,)),
        Recipe(name="corrections", stages=(Method.SELF_DISTILLATION,)),
        Recipe(name="practice", stages=(Method.REINFORCEMENT,)),
        Recipe(name="supervised_then_practice", stages=(Method.SFT, Method.REINFORCEMENT)),
    )

    def __init__(
        self,
        desk: Desk,
        trials: TrialPolicy,
        sets: dict[str, tuple[str, ...]],
        parallel: int = 1,
        tuning: TuningPolicy | None = None,
        preparation: float = 3600,
    ):
        """sets says which case sets belong to each sealed holdout. parallel is how many trials run
        at once. With tuning, each recipe first looks for its best settings, all under the same
        limits. preparation is the compute for finding out which methods can be tried at all."""
        self.desk, self.trials, self.sets = desk, trials, sets
        self.parallel, self.tuning, self.preparation = parallel, tuning, preparation
        self._scale, self._place, self._family = desk.scale, desk.place, desk.place.family

    @property
    def maximum_compute(self) -> float:
        tuned = self.tuning.total_compute * len(self.recipes) if self.tuning else 0
        return self.trials.total_compute + self.preparation + tuned

    def parent(self) -> str:
        return self.desk.in_use()

    def policies(self) -> dict[str, str]:
        return self.desk.policies()

    def _parent_model(self) -> str:
        return self.desk.model(self.desk.find_bundle(self.parent()).model.digest())[0]

    # Learning material

    def curate(self, key: str, frozen: Frozen) -> Curated:
        """The live requests up to the cutoff, with the right answers, and more of the same kind."""
        seen = self.desk.seen(frozen.cutoff)
        origins = {case.case_id: task.record_id for task, _, case in seen}
        found = [*(case for _, _, case in seen), *self._place.practice(self._scale.practice)]
        # Without anything that is used for measuring.
        kept = _measured_requests(self.desk.work_name)
        unique = {_request(self._family, case): case for case in reversed(found)}
        cases = sorted((c for k, c in unique.items() if k not in kept), key=lambda c: c.case_id)
        random.Random(0).shuffle(cases)
        expert = Provenance(source="simulator", producer="expert")
        dataset_id, answers = self._examples(cases, None, expert, origins)
        path = self.desk.files.folder / f"{dataset_id}.json"
        about = {
            "cases": [case.model_dump(mode="json") for case in cases],
            "answers": [vars(demo) for demo in answers],
            "origins": origins,
        }
        path.write_text(json.dumps(about))
        return Curated(dataset_id=dataset_id)

    def _examples(
        self,
        cases: Sequence[Case],
        attempts: Mapping[str, Receipt] | None,
        made_by: Provenance,
        origins: Mapping[str, str] | None = None,
    ) -> tuple[str, list[Demonstration]]:
        practice = make_demonstrations(
            self.desk.ledger,
            self.desk.access,
            self.desk.files.folder / "rows",
            0,
            attempts,
            made_by,
            self._family,
            cases,
            # Work that died halfway stays in the ledger under its own tag and is never used.
            f"#{uuid4().hex[:12]}",
            origins,
        )
        return practice.dataset.record_id, practice.demonstrations

    def material(self, dataset_id: str) -> Material:
        found = json.loads((self.desk.files.folder / f"{dataset_id}.json").read_text())
        answers = [Demonstration(**demo) for demo in found["answers"]]
        return Material(
            dataset_id,
            tuple(Case.model_validate(case) for case in found["cases"]),
            {_opening(demo): demo for demo in answers},
            found["origins"],
        )

    def verified(
        self, material: Material, cases: Sequence[Case], receipts: list[Receipt], producer: str
    ) -> tuple[str, list[Demonstration]]:
        """Only the attempts that turn out right when they are taken again. Kept, so that a restart
        leads to the same dataset and so to the same training job."""
        name = digest_of([material.dataset_id, producer, *(r.model_dump_json() for r in receipts)])
        path = self.desk.files.folder / f"examples-{name[7:19]}.json"
        if not path.exists():
            dataset_id, demos = self._examples(
                cases,
                {receipt.case_id: receipt for receipt in receipts},
                Provenance(source="simulator", producer=producer),
                material.origins,
            )
            unfinished = path.with_suffix(f".{uuid4().hex[:8]}")
            unfinished.write_text(json.dumps([dataset_id, [vars(demo) for demo in demos]]))
            unfinished.replace(path)
        dataset_id, stored = json.loads(path.read_text())
        return dataset_id, [Demonstration(**demo) for demo in stored]

    # Deciding what to do

    def diagnose(self, key: str, data: Curated) -> Diagnosed:
        """Look at the latest failures: could anybody solve them, and does advice help?"""
        seen = self.desk.seen()
        last = sorted({task.decision_at for task, _, _ in seen})[-PERIODS:]
        cases = [c for task, o, c in seen if task.decision_at in last and not o.success]
        failures = [Failure(case_id=case.case_id) for case in cases]
        if len(cases) >= DIAGNOSIS.minimum_failures:
            solvable, repaired = self._solved_by_expert(cases), self._solved_with_advice(cases)
            failures = [
                Failure(
                    case_id=case.case_id,
                    solvable=case.case_id in solvable,
                    repaired=case.case_id in repaired,
                )
                for case in cases
            ]
        found = diagnose(failures, DIAGNOSIS)
        return Diagnosed(next_step=found.next_step, reason=found.reason)

    def _by_expert(self, cases: Sequence[Case]) -> list[Receipt]:
        spec, simulator, expert = self.desk.spec, self._family.simulator(), self._family.expert
        return [run_attempt(spec, simulator, case, expert(case)).receipt for case in cases]

    def _solved_by_expert(self, cases: list[Case]) -> set[str]:
        return self._solved(self._by_expert(cases))

    def _solved_with_advice(self, cases: list[Case]) -> set[str]:
        spec = self.desk.spec
        advised = spec.model_copy(update={"instructions": spec.instructions + self._place.advice})
        engine = self.desk.engine_of(self.desk.find_bundle(self.parent()))
        parallel, simulator = self._scale.parallel, self._family.simulator()
        run = run_cases(advised, simulator, cases, engine, Decoding(), parallel=parallel)
        return self._solved(run.receipts)

    def _solved(self, receipts: list[Receipt]) -> set[str]:
        scores = grade_all(self._family.grader(), receipts)
        return {score.case_id for score in scores if score.success and not score.errors}

    def evidence(self, material: Material) -> tuple[Supervision, float]:
        """What each method needs, found out instead of assumed. Also the compute that took."""
        desk, spent = self.desk, 0.0
        cases = material.cases[: self._scale.qualify]
        shown = tuple(f"input.{field.name}" for field in desk.spec.inputs) + ATTEMPT_FIELDS

        def scores(asked: Asked) -> list[CaseScore]:
            nonlocal spent
            receipts, seconds = desk.ask(asked)
            spent += seconds
            return grade_all(self._family.grader(), receipts)

        now = scores(self.asked(self._parent_model(), cases, retry=False))

        def gain(asked: Asked) -> float:
            return compare(now, scores(asked), desk.acceptance.confidence).interval[0]

        teacher = None
        if desk.platform.teacher is not None:
            allowed = all(desk.access.allows(name, Use.TEACHER) for name in shown)
            # A teacher that may not see the work is not asked. eligible says why.
            available, proven = True, 0.0
            try:
                proven = gain(self.to_teacher(cases, retry=False)) if allowed else 0.0
            except JobFailed:
                # The other methods can do without it.
                available = False
            teacher = TeacherEvidence(fields=shown, proven_gain=proven, available=available)
        supervision = Supervision(
            demonstrations=len(material.answers),
            minimum_demonstrations=20,
            trained_fields=shown,
            teacher=teacher,
            corrections=CorrectionEvidence(
                verified=len(material.cases),
                proven_gain=gain(self.with_notes(UNTRAINED, cases, retry=False)),
            ),
            environment=self._environment(),
        )
        return supervision, spent

    def _environment(self) -> EnvironmentEvidence:
        """Does the simulator do what the real systems did, and do two ways of judging agree?"""
        family, recordings = self._family, self.desk.recordings()
        receipts = [receipt for _, receipt in recordings]
        verified = verify_simulator(self.desk.spec, family.simulator(), recordings)
        first, again = (grade_all(family.grader(), receipts) for _ in range(2))
        # The second judge looks only at whether the systems end up as the expert leaves them.
        cases = {case.case_id: case for _, _, case in self.desk.seen()}
        known = [(r, s) for r, s in zip(receipts, first, strict=True) if r.case_id in cases]
        right = self._by_expert([cases[receipt.case_id] for receipt, _ in known])
        agree = all(
            score.success == (receipt.final_state == expert.final_state)
            for (receipt, score), expert in zip(known, right, strict=True)
        )
        return EnvironmentEvidence(
            reproduces_recordings=bool(recordings) and not verified.unreliable_tools,
            grader_reliable=first == again and agree and bool(known),
            interactive=getattr(family.simulator(), "interactive", False),
        )

    # Attempts to learn from

    def asked(self, model: str, cases: Sequence[Case], retry: bool = True, **told: Any) -> Asked:
        """The first try is the model's best guess. With retry, failed cases are tried again."""
        again = [Decoding(temperature=0.7, seed=seed) for seed in (1, 2)] if retry else []
        return Asked(
            work=self.desk.work_name,
            model=model,
            decodings=(Decoding(), *again),
            cases=tuple(cases),
            **told,
        )

    def to_teacher(self, cases: Sequence[Case], retry: bool = True) -> Asked:
        teacher = self.desk.platform.teacher
        assert teacher is not None
        return self.asked(teacher, cases, retry, instructions=self._place.teacher_advice)

    def with_notes(self, model: str, cases: Sequence[Case], retry: bool = True) -> Asked:
        return self.asked(model, cases, retry, notes=notes_for(cases, self._family))

    # Choosing

    def select(self, key: str, data: Curated, maximum_compute: float) -> Selected:
        desk, material = self.desk, self.material(data.dataset_id)
        supervision, spent = self.evidence(material)
        eligibility = eligible(self.recipes, supervision, desk.access)
        runner = _Trainer(self, material)
        if self.tuning is not None:
            found = [tune(r, SETTINGS, runner, self.tuning) for r in eligibility.recipes]
            spent += sum(setting.compute for tuned in found for setting in tuned.tried)
            eligibility = eligibility.model_copy(
                update={"recipes": tuple(tuned.recipe for tuned in found)}
            )
        policy = self.trials
        if maximum_compute - spent < policy.total_compute:
            policy = policy.model_copy(update={"total_compute": max(maximum_compute - spent, 1)})
        # Only matters if the compute is too little for all of them.
        eligibility = order_by_experience(eligibility, self._past(), policy, {desk.spec.scope_id})
        # The incumbent takes part as it is: a candidate has to beat it.
        together = self._place.together(self._place.validation[-1])
        decision = select(
            eligibility,
            desk.measured(self._parent_model(), self._place.validation)[0],
            runner,
            desk.acceptance,
            policy,
            family_of=together,
            parallel=self.parallel,
        )
        path = self._decision_path(decision.digest()[7:19])
        path.write_text(decision.model_dump_json(indent=2))
        path.with_suffix(".evidence").write_text(supervision.model_dump_json(indent=2))
        trials = {t.candidate_model: t.record_id for t in desk.session("trainer").all(Trial)}
        desk.session("trainer").append(
            Selection(
                scope_id=desk.spec.scope_id,
                provenance=SOURCE,
                incumbent=decision.incumbent,
                candidate_model=decision.candidate,
                trial_ids=tuple(
                    dict.fromkeys(
                        trials[note.candidate]
                        for note in decision.trials
                        if note.candidate in trials
                    )
                ),
                decision=decision.digest(),
                reason=decision.reason,
            )
        )
        return Selected(
            candidate=decision.candidate,
            compute=decision.compute + spent,
            reason=decision.reason,
        )

    def _decision_path(self, name: str) -> Path:
        return self.desk.files.folder / f"decision-{self.desk.workflow}-{name}.json"

    def _past(self) -> list[Past]:
        scope, workflow = self.desk.spec.scope_id, self.desk.workflow
        found = sorted(self._decision_path("x").parent.glob(f"decision-{workflow}-*.json"))
        return [
            Past(Decision.model_validate_json(path.read_text()), scope, workflow) for path in found
        ]

    # Testing and releasing

    def test(self, key: str, candidate: str, holdout: str) -> Tested:
        desk = self.desk
        parent, new_name = self._parent_model(), desk.model(candidate)[0]
        reasons, gains, cases = [], [], 0
        kept = self._kept(new_name)
        retention = {"earlier_releases": all(kept.values())}
        for name in self.sets[holdout]:
            old, _ = desk.measured(parent, (name,))
            new, slowest = desk.measured(new_name, (name,))
            together = self._place.together(name)
            comparison = compare(old, new, desk.acceptance.confidence, family_of=together)
            verdict = judge(desk.acceptance, comparison, slowest, retention)
            reasons += [f"{name}: {reason}" for reason in verdict.reasons]
            gains.append(comparison.gain)
            cases += comparison.cases
        reasons += [f"lost what {name} could do" for name, still in kept.items() if not still]
        curator, evaluator = desk.session("curator"), desk.session("evaluator")
        snapshot = curator.take_snapshot([], SOURCE)
        about: dict[str, Any] = {"scope_id": desk.spec.scope_id, "provenance": SOURCE}
        data = DatasetVersion(
            **about,
            snapshot_id=snapshot.record_id,
            split=Split.RELEASE,
            content=digest_of(list(self.sets[holdout])),
            row_count=cases,
        )
        curator.append(data)
        evaluation = Evaluation(
            **about,
            model=candidate,
            dataset_id=data.record_id,
            split=Split.RELEASE,
            grader_version=self._family.grader().version,
            case_count=cases,
            metrics={"accepted": float(not reasons), "smallest_gain": min(gains)},
            acceptance_policy_digest=desk.acceptance.digest(),
        )
        evaluator.append(evaluation)
        gained = ", ".join(f"{gain:+.3f}" for gain in gains)
        return Tested(
            accepted=not reasons,
            evaluation_id=evaluation.record_id,
            reason="; ".join(reasons) or f"passed, gains {gained}",
        )

    def _kept(self, candidate: str) -> dict[str, bool]:
        """Compared with every model that was ever released, not only with the last one. Otherwise a
        skill could fade a little each time."""
        desk, first = self.desk, self._place.validation[:1]
        released = {
            desk.model(desk.find_bundle(release.model).model.digest())[0]
            for release in desk.session("releaser").all(Release)
            if release.decision is ReleaseDecision.PROMOTE
            and release.model in {bundle.digest() for bundle in desk.bundles()}
        }
        limit = desk.acceptance.maximum_slice_loss
        new = desk.measured(candidate, first)[0] if released else []
        skills = {name: (desk.measured(name, first)[0], new) for name in sorted(released)}
        return retained(skills, 0.02 if limit is None else limit, desk.acceptance.confidence)

    def _shadow(self, new: Bundle, seed: int) -> tuple[str, ...]:
        """The candidate gets copies of requests while the model in use answers them."""
        desk, scale = self.desk, self._scale
        old = desk.engine_of(desk.find_bundle(self.parent()))
        cases = self._place.unfamiliar(seed, scale.shadowed)
        shadow = Shadow(old, desk.engine_of(new), desk.spec, 10_000, scale.parallel)
        simulator = self._family.simulator()
        run_cases(desk.spec, simulator, cases, shadow, Decoding(), parallel=scale.parallel)
        report = shadow.finish()
        obstacles = report.obstacles(
            ShadowPolicy(
                minimum_compared=max(20, scale.shadowed),
                maximum_dropped=0,
                maximum_failed=0.01,
                maximum_invalid=desk.acceptance.maximum_invalid_output_rate,
                maximum_latency_ms=desk.acceptance.maximum_latency_ms,
            )
        )
        told = {
            "compared": report.compared,
            "same_action": report.same_action,
            "invalid": report.invalid,
            "failed": report.failed,
            "obstacles": obstacles,
        }
        path = desk.files.folder / f"shadow-{new.digest()[7:19]}.json"
        path.write_text(json.dumps(told, indent=2))
        return obstacles

    def release(self, key: str, candidate: str, tested: Tested, guard: Guard) -> Released:
        desk, family = self.desk, self._family
        new = desk.bundle(desk.model(candidate)[1], tested.evaluation_id)
        rollouts: list[Rollout] = []

        def prepare(guard: Guard) -> Rollout:
            old = desk.find_bundle(self.parent())
            rollouts.append(
                Rollout(
                    desk.session("releaser"),
                    (old, desk.engine_of(old)),
                    (new, desk.engine_of(new)),
                    desk.acceptance,
                    self._rollout_policy(),
                    desk.served.append,
                    objection=guard,
                )
            )
            return rollouts[-1]

        # Other people's requests than any seen before, in unfamiliar words.
        first = seed = 7000 + int(digest_of(key)[7:11], 16) * 100

        def traffic() -> None:
            nonlocal seed
            seed += 1
            rollout = rollouts[-1]

            def one(case: Case) -> None:
                used = rollout.bundle_for(case.case_id)
                agent = ModelAgent(rollout.engine_for(case.case_id), Decoding())
                receipt = run_attempt(desk.spec, family.simulator(), case, agent).receipt
                errors = family.grader().grade(receipt).errors
                if errors:
                    # Whoever asks why a model was withdrawn needs to see what it did.
                    kept = {"bundle": used, "errors": errors, "receipt": receipt.model_dump_json()}
                    with (desk.files.folder / "release-errors.jsonl").open("a") as file:
                        file.write(json.dumps(kept) + "\n")
                rollout.report_outcome(case.case_id, used, errors)
                # Not only between batches, because a batch can take very long.
                rollout.check()

            cases = self._place.unfamiliar(seed, self._scale.traffic)
            with ThreadPoolExecutor(self._scale.parallel) as pool:
                list(pool.map(one, cases))

        released = roll_out(
            desk.session("releaser"),
            desk.acceptance,
            desk.original,
            new.digest(),
            guard,
            prepare,
            traffic,
            lambda: self._shadow(new, first),
        )
        if rollouts and rollouts[-1].receipt is not None:
            path = desk.files.folder / "rollback.json"
            path.write_text(rollouts[-1].receipt.model_dump_json(indent=2))
        return released

    def _rollout_policy(self) -> RolloutPolicy:
        return RolloutPolicy(
            share=0.5,
            minimum_outcomes=self._scale.minimum_outcomes,
            maximum_wait_seconds=3600,
            pace_after_seconds=600,
            critical_errors=self.desk.acceptance.unacceptable_errors,
            maximum_latency_ms=self.desk.acceptance.maximum_latency_ms,
            maximum_recovery_seconds=30,
        )


class ReadyMade(Steps):
    """Offers a model that exists already, such as a poor one to see what happens if it gets
    through."""

    def __init__(
        self, desk: Desk, trials: TrialPolicy, sets: Any, candidate: str, why: str = "a drill"
    ) -> None:
        super().__init__(desk, trials, sets)
        self._candidate, self._why = candidate, why

    def curate(self, key: str, frozen: Frozen) -> Curated:
        return Curated(dataset_id="none")

    def diagnose(self, key: str, data: Curated) -> Diagnosed:
        return Diagnosed(next_step=NextStep.TRAIN, reason=self._why)

    def select(self, key: str, data: Curated, maximum_compute: float) -> Selected:
        return Selected(candidate=self._candidate, compute=0, reason=self._why)


class _Trainer:
    """Runs any recipe, stage by stage. All of them get the same requests and the same limit."""

    def __init__(self, steps: Steps, material: Material) -> None:
        self._steps, self._desk, self._material = steps, steps.desk, material

    def run(self, recipe: Recipe, effort: float, seed: int, compute: float) -> TrialResult:
        desk, spent = self._desk, 0.0
        model, manifest = UNTRAINED, desk.base
        for number, stage in enumerate(recipe.stages, 1):
            dataset_id, lesson, seconds = self._lesson(stage, model, effort, spent)
            # Making the examples is part of what the method costs.
            spent += seconds
            if spent >= compute:
                raise TrialFailed(f"preparing for {stage} took all the compute", spent)
            settings: dict[str, Any] = dict(recipe.settings) if number == len(recipe.stages) else {}
            if stage is Method.REINFORCEMENT:
                steps = max(1, round(effort * desk.scale.reinforcement_steps))
                settings = {"steps": steps, **settings}
            job = JOBS[stage](
                base=manifest.digest(),
                dataset_id=dataset_id,
                seed=seed,
                # Loading and saving count too, and need their share of the time.
                max_minutes=TRAINING_SHARE * (compute - spent) / 60,
                **({} if stage is Method.REINFORCEMENT else {"epochs": 1}),
                **settings,
            )
            model, manifest, seconds = self._teach(stage, job, lesson, model, compute - spent)
            spent += seconds
        scores, slowest = desk.measured(model, desk.place.validation)
        return TrialResult(manifest.digest(), scores, slowest, spent)

    def _lesson(
        self, method: Method, model: str, effort: float, spent: float
    ) -> tuple[str, Lesson, float]:
        """The dataset, what this method takes from it, and the seconds that took."""
        steps, material = self._steps, self._material
        cases = material.share(effort)
        if method is Method.REINFORCEMENT:
            return material.dataset_id, Lesson(cases=cases), 0
        if method is Method.SFT:
            openings = notes_for(cases, self._desk.place.family)
            answers = [material.answers[o] for o in openings if o in material.answers]
            return material.dataset_id, Lesson(answers), 0
        by_teacher = method is Method.DISTILLATION
        asked = steps.to_teacher(cases) if by_teacher else steps.with_notes(model, cases)
        try:
            receipts, seconds = self._desk.ask(asked)
        except JobFailed as failed:
            raise TrialFailed(failed.message, spent) from failed
        try:
            made_by = f"{method}/{asked.model}"
            dataset_id, demos = steps.verified(material, cases, receipts, made_by)
        except ContractError as problem:
            if problem.code != "no_demonstrations":
                raise
            raise TrialFailed(problem.message, spent + seconds) from problem
        return dataset_id, Lesson(demos, asked.notes or {}), seconds

    def _teach(
        self, method: Method, job: TrainingJob, lesson: Lesson, start: str, limit: float
    ) -> tuple[str, ModelManifest, float]:
        desk = self._desk
        # Named after everything that decides the result, so the same training is the same job.
        name = f"cycle-{digest_of([method, job.digest(), lesson.to_json()])[7:19]}"
        key = f"train/{name}"
        about: dict[str, Any] = {
            "scope_id": desk.spec.scope_id,
            "provenance": SOURCE,
            "method": method,
            "parent_model": job.base,
            "dataset_id": job.dataset_id,
            "recipe": {
                **job.model_dump(mode="json"),
                "examples": len(lesson.demonstrations),
                "cases": len(lesson.cases),
            },
            "seed": job.seed,
        }
        try:
            metrics, manifest_json = desk.book.result(
                key,
                lambda: desk.platform.teach(key, name, desk.work_name, method, job, lesson, start),
                desk.platform.attach,
                desk.platform.wait,
            )
        except JobFailed as failed:
            # One method that breaks must not end the others' chance.
            desk.session("trainer").append(Trial(**about, status=TrialStatus.FAILED))
            raise TrialFailed(f"{method} failed: {failed.message}", limit) from failed
        manifest = ModelManifest.model_validate_json(manifest_json)
        desk.know(name, manifest)
        desk.session("trainer").append(
            Trial(
                **about,
                record_id=f"trial-{name}",
                status=TrialStatus.COMPLETED,
                candidate_model=manifest.digest(),
            )
        )
        return name, manifest, float(metrics["seconds"])


def _opening(demo: Demonstration) -> str:
    return str(demo.messages[1]["content"])


def _request(family: Family, case: Case) -> tuple[str, ...]:
    return tuple(near_key(case.inputs[name]) for name in family.duplicate_on)


@cache
def _measured_requests(work: str) -> frozenset[tuple[str, ...]]:
    place = WORKPLACES[work]
    return frozenset(
        _request(place.family, case) for chosen in place.sets.values() for case in chosen.cases()
    )
