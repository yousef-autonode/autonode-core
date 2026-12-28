"""The whole learning cycle on simulated helpdesk work: notice, train, test, release, roll back.

Everything decided here is decided by the engine. A Platform supplies what needs a GPU: training,
measuring and serving. The tests use one with scripted models, jobs/full_cycle.py a real one.
"""

import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from autonode_core.capture import Recorder
from autonode_core.continual import (
    AutonomyPolicy,
    Curated,
    Cycle,
    Diagnosed,
    Frozen,
    Guard,
    JobBook,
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
    Selection,
    Split,
    Task,
    Trial,
    TrialStatus,
)
from autonode_core.contracts.base import digest_of
from autonode_core.data import near_key
from autonode_core.environments import Case, Receipt, run_attempt
from autonode_core.evaluation import CaseScore, compare, grade_all, judge
from autonode_core.models import Decoding, Engine, ModelAgent, ModelManifest, run_cases
from autonode_core.policy import AcceptancePolicy, AccessPolicy
from autonode_core.release import Bundle, Rollout, RolloutPolicy, Served, in_use
from autonode_core.selection import (
    DiagnosisPolicy,
    Failure,
    NextStep,
    Recipe,
    Supervision,
    TrialPolicy,
    TrialResult,
    diagnose,
    eligible,
    select,
)
from autonode_core.store import Ledger, Session
from autonode_core.training import TrainingJob
from autonode_testbench.helpdesk import HELPDESK, generate_cases, sentence_of
from autonode_testbench.measure import DEVELOPMENT, DEVELOPMENT_REWORDED, CaseSet
from autonode_testbench.practice import make_demonstrations, practice_cases
from autonode_testbench.wording import STANDARD, development

SOURCE = Provenance(source="simulator", producer="helpdesk")
START = datetime(2027, 1, 1, tzinfo=UTC)
PERIOD = timedelta(days=1)
PERIODS = 2

# Sealed from training, but their sentences were seen while building. So a pass here proves that the
# cycle works, not that the model is good.
SETS = {
    "validation-standard": DEVELOPMENT,
    "validation-reworded": DEVELOPMENT_REWORDED,
    "holdout-1-standard": CaseSet(510, lambda: STANDARD),
    "holdout-1-reworded": CaseSet(610, development),
    "holdout-2-standard": CaseSet(511, lambda: STANDARD),
    "holdout-3-standard": CaseSet(512, lambda: STANDARD),
}
VALIDATION = ("validation-standard", "validation-reworded")

# What a person would try before training anything.
ADVICE = (
    " Before you change anything, look up the request to see who sent it, and look up the record it"
    " is about. If that record is not the sender's own, change nothing and close the request as"
    " rejected. If an order times out, look up the record, and order again only if it is not there."
)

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
DIAGNOSIS = DiagnosisPolicy(minimum_failures=20, maximum_outside_share=0.3, enough_repaired=0.9)


@dataclass(frozen=True)
class Scale:
    """How much of everything. The tests use far less than a real run."""

    cases_per_period: int = 150
    practice: int = 3000
    # Fewer cases in every set, or None for all of them.
    measured: int | None = None
    traffic: int = 100
    minimum_outcomes: int = 300
    # Half goes to each model. Replies were timed one by one, so a crowd would look like slowness.
    parallel: int = 4


class Platform(Protocol):
    """Starts jobs that need a GPU. Each key must lead to one job only."""

    def train(self, key: str, name: str, job: TrainingJob, demos: list[dict[str, Any]]) -> Call:
        """Gives the metrics and the new model's manifest as JSON."""
        ...

    def measure(self, key: str, model: str, sets: tuple[str, ...], count: int | None) -> Call:
        """Gives {set: {"receipts": [...], "ms": slowest twentieth}}. model is a folder name."""
        ...

    def attach(self, call_id: str) -> Call: ...

    def wait(self, call: Call) -> Any: ...

    def engine(self, model: str) -> Engine: ...


UNTRAINED = "untrained"


def chosen_sets(names: Sequence[str], count: int | None) -> dict[str, CaseSet]:
    return {n: replace(SETS[n], count=count) if count else SETS[n] for n in names}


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


class Helpdesk:
    """One helpdesk whose model looks after itself. Make a new one after a crash: it carries on."""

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
    ) -> None:
        self.files, self.platform, self.workflow = files, platform, workflow
        self.access, self.acceptance = access, acceptance
        self.base, self.environment = base, environment
        self.scale = scale or Scale()
        self.ledger = Ledger(files.folder / f"{workflow}.sqlite")
        self.journal = files.journal()
        self.book = JobBook(files.folder / "jobs.sqlite")
        self.spec = HELPDESK.spec()
        self.original = self._bundle(base, None).digest()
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
        known = json.loads(self._models.read_text())
        known[manifest.digest()] = [name, manifest.model_dump_json()]
        self._models.write_text(json.dumps(known))

    def _model(self, digest: str) -> tuple[str, ModelManifest]:
        name, manifest = json.loads(self._models.read_text())[digest]
        return name, ModelManifest.model_validate_json(manifest)

    def _bundle(self, model: ModelManifest, evaluation_id: str | None) -> Bundle:
        return Bundle(
            scope_id=self.spec.scope_id,
            model=model,
            task_spec_digest=self.spec.digest(),
            decoding=Decoding(),
            environment=self.environment,
            evaluation_id=evaluation_id,
        )

    def _find_bundle(self, digest: str) -> Bundle:
        """Rebuilt from what is on record, and checked against its digest."""
        evaluations = self.session("evaluator").all(Evaluation)
        options = [self._bundle(self.base, None)]
        options += [self._bundle(self._model(e.model)[1], e.record_id) for e in evaluations]
        return next(bundle for bundle in options if bundle.digest() == digest)

    def engine_of(self, bundle: Bundle) -> Engine:
        return self.platform.engine(self._model(bundle.model.digest())[0])

    # Ordinary work

    def work(self, seed: int, handle: Callable[[Case], Engine]) -> None:
        """One period of requests, recorded as they are handled and judged by the helpdesk."""
        cases = generate_cases(seed, self.scale.cases_per_period, development())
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
            result = run_attempt(self.spec, HELPDESK.simulator(), case, agent, listener=recorder)
            recorder.end(result.status)
            recorder.flush()
            [score] = grade_all(HELPDESK.grader(), [result.receipt])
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
        engine = self.engine_of(self._find_bundle(self.in_use()))
        for seed in seeds:
            self.work(seed, lambda case: engine)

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
            maximum_compute=steps.trials.total_compute,
            holdouts=holdouts,
            approved_by=self.acceptance.approved_by or "nobody",
        )
        return run_cycle(self.journal, frozen, steps, policy, self.acceptance)

    # Measuring

    def measured(self, model: str, sets: tuple[str, ...]) -> tuple[list[CaseScore], float]:
        """Scored here, from the receipts alone. Each model does each set once."""
        key = f"measure/{model}/{'+'.join(sets)}"
        found = self.book.result(
            key,
            lambda: self.platform.measure(key, model, sets, self.scale.measured),
            self.platform.attach,
            self.platform.wait,
        )
        receipts = [
            Receipt.model_validate_json(line) for name in sets for line in found[name]["receipts"]
        ]
        slowest = max(found[name]["ms"] for name in sets)
        return grade_all(HELPDESK.grader(), receipts), slowest

    def close(self) -> None:
        self.ledger.close()
        self.journal.close()
        self.book.close()


def _by_sentence(score: CaseScore) -> str:
    """Cases with the same sentence are solved or missed together."""
    return sentence_of(score.case_id)


def _by_person(score: CaseScore) -> str:
    return score.family


class Steps:
    """What a cycle does at the helpdesk. It holds nothing that a restart may lose."""

    recipes: tuple[Recipe, ...] = (
        Recipe(name="supervised", stages=(Method.SFT,), settings={"learning_rate": 1e-4}),
        Recipe(name="supervised_gentle", stages=(Method.SFT,), settings={"learning_rate": 3e-5}),
        Recipe(name="teacher", stages=(Method.DISTILLATION,)),
    )

    def __init__(self, desk: Helpdesk, trials: TrialPolicy, sets: dict[str, tuple[str, ...]]):
        """sets says which case sets belong to each sealed holdout."""
        self.desk, self.trials, self.sets = desk, trials, sets
        self._scale = desk.scale

    def parent(self) -> str:
        return self.desk.in_use()

    def policies(self) -> dict[str, str]:
        return self.desk.policies()

    def _practice(self) -> list[Case]:
        """Without anything that the sealed sets or the live work use."""
        kept = {near_key(c.inputs["message"]) for chosen in SETS.values() for c in chosen.cases()}
        found = practice_cases(self._scale.practice)
        return [case for case in found if near_key(case.inputs["message"]) not in kept]

    def curate(self, key: str, frozen: Frozen) -> Curated:
        # Work that died halfway stays in the ledger under its own tag and is never used.
        tag = "#" + digest_of([key, len(self.desk.session("reader").all(Task))])[7:19]
        practice = make_demonstrations(
            self.desk.ledger,
            self.desk.access,
            self.desk.files.folder / "rows",
            0,
            cases=self._practice(),
            tag=tag,
        )
        # Rebuilding the examples later must give the same ones, so they are kept beside the rows.
        examples = json.dumps([asdict(demo) for demo in practice.demonstrations])
        (self.desk.files.folder / f"{practice.dataset.record_id}.json").write_text(examples)
        return Curated(dataset_id=practice.dataset.record_id)

    def diagnose(self, key: str, data: Curated) -> Diagnosed:
        """Look at the latest failures: could anybody solve them, and does advice help?"""
        desk = self.desk
        reader = desk.session("reader")
        live = [t for t in reader.all(Task) if t.provenance == SOURCE]
        last = sorted({t.decision_at for t in live})[-PERIODS:]
        failed = set()
        for task in live:
            outcome = reader.outcome(task.record_id)
            if task.decision_at in last and outcome is not None and not outcome.success:
                failed.add(task.source_ref)
        seeds = sorted({int(ref[1:].split("-")[0]) for ref in failed})
        cases = [
            case
            for seed in seeds
            for case in generate_cases(seed, self._scale.cases_per_period, development())
            if case.case_id in failed
        ]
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

    def _solved_by_expert(self, cases: list[Case]) -> set[str]:
        spec, simulator = self.desk.spec, HELPDESK.simulator()
        results = [run_attempt(spec, simulator, case, HELPDESK.expert(case)) for case in cases]
        return _solved([result.receipt for result in results])

    def _solved_with_advice(self, cases: list[Case]) -> set[str]:
        spec = self.desk.spec
        advised = spec.model_copy(update={"instructions": spec.instructions + ADVICE})
        engine = self.desk.engine_of(self.desk._find_bundle(self.parent()))
        parallel = self._scale.parallel
        run = run_cases(advised, HELPDESK.simulator(), cases, engine, Decoding(), parallel=parallel)
        return _solved(run.receipts)

    def select(self, key: str, data: Curated, maximum_compute: float) -> Selected:
        desk = self.desk
        parent = desk._find_bundle(self.parent()).model.digest()
        demos = json.loads((desk.files.folder / f"{data.dataset_id}.json").read_text())
        evidence = Supervision(
            demonstrations=len(demos),
            minimum_demonstrations=20,
            trained_fields=("input.message", "event.tool_call.tool_args"),
        )
        policy = self.trials.model_copy(
            update={"total_compute": min(maximum_compute, self.trials.total_compute)}
        )
        decision = select(
            eligible(self.recipes, evidence, desk.access),
            desk.measured(desk._model(parent)[0], VALIDATION)[0],
            _Trainer(desk, data.dataset_id, demos),
            desk.acceptance,
            policy,
            family_of=_by_sentence,
        )
        path = desk.files.folder / f"decision-{decision.digest()[7:19]}.json"
        path.write_text(decision.model_dump_json(indent=2))
        trials = {t.candidate_model: t.record_id for t in desk.session("trainer").all(Trial)}
        desk.session("trainer").append(
            Selection(
                scope_id=desk.spec.scope_id,
                provenance=SOURCE,
                incumbent=decision.incumbent,
                candidate_model=decision.candidate,
                trial_ids=tuple(
                    trials[note.candidate] for note in decision.trials if note.candidate in trials
                ),
                decision=decision.digest(),
                reason=decision.reason,
            )
        )
        return Selected(
            candidate=decision.candidate, compute=decision.compute, reason=decision.reason
        )

    def test(self, key: str, candidate: str, holdout: str) -> Tested:
        desk = self.desk
        parent = desk._model(desk._find_bundle(self.parent()).model.digest())[0]
        reasons, gains, cases = [], [], 0
        for name in self.sets[holdout]:
            old, _ = desk.measured(parent, (name,))
            new, slowest = desk.measured(desk._model(candidate)[0], (name,))
            # Standard cases have one sentence per kind, so there only people can be resampled.
            together = _by_person if name.endswith("standard") else _by_sentence
            comparison = compare(old, new, desk.acceptance.confidence, family_of=together)
            verdict = judge(desk.acceptance, comparison, slowest)
            reasons += [f"{name}: {reason}" for reason in verdict.reasons]
            gains.append(comparison.gain)
            cases += comparison.cases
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
            grader_version=HELPDESK.grader().version,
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

    def release(self, key: str, candidate: str, tested: Tested, guard: Guard) -> Released:
        desk = self.desk
        new = desk._bundle(desk._model(candidate)[1], tested.evaluation_id)
        rollouts: list[Rollout] = []

        def prepare(guard: Guard) -> Rollout:
            old = desk._find_bundle(self.parent())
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
        seed = 7000 + int(digest_of(key)[7:11], 16) * 100

        def traffic() -> None:
            nonlocal seed
            seed += 1
            rollout = rollouts[-1]

            def one(case: Case) -> None:
                used = rollout.bundle_for(case.case_id)
                agent = ModelAgent(rollout.engine_for(case.case_id), Decoding())
                receipt = run_attempt(desk.spec, HELPDESK.simulator(), case, agent).receipt
                errors = HELPDESK.grader().grade(receipt).errors
                if errors:
                    # Whoever asks why a model was withdrawn needs to see what it did.
                    kept = {"bundle": used, "errors": errors, "receipt": receipt.model_dump_json()}
                    with (desk.files.folder / "release-errors.jsonl").open("a") as file:
                        file.write(json.dumps(kept) + "\n")
                rollout.report_outcome(case.case_id, used, errors)
                # Not only between batches, because a batch can take very long.
                rollout.check()

            cases = generate_cases(seed, self._scale.traffic, development())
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
        self, desk: Helpdesk, trials: TrialPolicy, sets: Any, candidate: str, why: str = "a drill"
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
    def __init__(self, desk: Helpdesk, dataset_id: str, demos: list[dict[str, Any]]) -> None:
        self._desk, self._dataset, self._demos = desk, dataset_id, demos

    def run(self, recipe: Recipe, effort: float, seed: int, compute: float) -> TrialResult:
        desk = self._desk
        demos = self._demos[: max(1, round(effort * len(self._demos)))]
        settings: dict[str, Any] = dict(recipe.settings)
        job = TrainingJob(
            base=desk.base.digest(),
            dataset_id=self._dataset,
            seed=seed,
            epochs=1,
            max_minutes=compute / 60,
            **settings,
        )
        # Named after everything that decides the result, so the same trial is the same job.
        name = f"cycle-{digest_of([job.digest(), len(demos)])[7:19]}"
        key = f"train/{name}"
        metrics, manifest_json = desk.book.result(
            key,
            lambda: desk.platform.train(key, name, job, demos),
            desk.platform.attach,
            desk.platform.wait,
        )
        manifest = ModelManifest.model_validate_json(manifest_json)
        desk.know(name, manifest)
        desk.session("trainer").append(
            Trial(
                record_id=f"trial-{name}",
                scope_id=desk.spec.scope_id,
                provenance=SOURCE,
                method=recipe.stages[-1],
                parent_model=job.base,
                dataset_id=job.dataset_id,
                recipe={**job.model_dump(mode="json"), "examples": len(demos)},
                seed=seed,
                status=TrialStatus.COMPLETED,
                candidate_model=manifest.digest(),
            )
        )
        scores, slowest = desk.measured(name, VALIDATION)
        return TrialResult(manifest.digest(), scores, slowest, float(metrics["seconds"]))


def _solved(receipts: list[Receipt]) -> set[str]:
    scores = grade_all(HELPDESK.grader(), receipts)
    return {score.case_id for score in scores if score.success and not score.errors}
