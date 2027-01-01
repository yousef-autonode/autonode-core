"""What one cycle does: gather, diagnose, try every method, test, and release.

It holds nothing that a restart may lose, and it decides nothing about the kind of work.
"""

import json
import random
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path
from typing import Any
from uuid import uuid4

from autonode_core import live
from autonode_core.agents import Harness, lead, replies_for
from autonode_core.continual import (
    Always,
    Curated,
    Diagnosed,
    Frozen,
    Guard,
    JobFailed,
    Permit,
    Released,
    Selected,
    Stopped,
    Tested,
    roll_out,
)
from autonode_core.contracts import (
    Correction,
    DatasetVersion,
    Evaluation,
    Event,
    Method,
    Provenance,
    Selection,
    Split,
    Trial,
    TrialStatus,
)
from autonode_core.contracts.base import digest_of
from autonode_core.contracts.expertise import Expertise, Purpose
from autonode_core.data import Behind
from autonode_core.environments import Action, Case, Receipt, Simulator, ToolCall, ToolResult
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.evaluation import (
    CaseScore,
    Risk,
    compare,
    grade_all,
    judge,
    retained,
    seen_by_guard,
)
from autonode_core.evaluation.compare import EVERYTHING, MISSED
from autonode_core.guard import good_work_stopped
from autonode_core.loop.deployment import Deployment
from autonode_core.loop.evidence import Lived, done_again
from autonode_core.loop.examples import record_examples
from autonode_core.loop.exams import Seen
from autonode_core.loop.memory import Memory, from_library, from_work, handled, marks
from autonode_core.loop.platform import Asked, Questions, opening
from autonode_core.loop.retries import Retries
from autonode_core.loop.workflow import Mistake, Worked, Workflow
from autonode_core.models import Decoding, Generation, ModelManifest
from autonode_core.models.engine import Message
from autonode_core.policy import Use
from autonode_core.release import Bundle, Rollout, RolloutPolicy, Shadow, ShadowPolicy, quarantined
from autonode_core.rubrics import require_trusted, trust_problems
from autonode_core.rubrics.scoring import PROGRAM
from autonode_core.selection import (
    Cause,
    CorrectionEvidence,
    Decision,
    EnvironmentEvidence,
    Failure,
    Finding,
    Past,
    Range,
    Recipe,
    Repair,
    Supervision,
    TeacherEvidence,
    TrialFailed,
    TrialResult,
    Tried,
    Writer,
    diagnose,
    eligible,
    find_causes,
    order_by_experience,
    repair,
    select,
    summarize,
    tune,
)
from autonode_core.training import JOBS, Demonstration, Lesson, TrainingJob, as_asked, explained
from autonode_core.training.explain import Led
from autonode_core.workflows import TaskSpec

LOOP = Provenance(source="autonode", producer="loop")
# What an attempt shows, besides the request.
ATTEMPT_FIELDS = (
    "event.tool_call.tool_name",
    "event.tool_call.tool_args",
    "event.tool_result.status",
    "event.tool_result.result",
    "event.model_response.text",
)
# Instead of an evaluation, for a candidate that was refused before its test began.
NOT_TESTED = "not_tested"
WITHDRAWN = (
    "it learned from a request for which permission was withdrawn, or from expertise that does not"
    " hold"
)
# What tuning looks through, for every method alike.
SETTINGS = {"learning_rate": Range(low=1e-5, high=3e-4, log=True)}
TRAINING_SHARE = 0.85
# How often two ways of looking at the same attempts may differ before a person must look.
MAXIMUM_DISAGREEMENT = 0.05
MAXIMUM_LENIENCE = 0.01
MAXIMUM_MISMATCH = 0.02
# The same for judges that mark by a rubric, counted in criteria. Two people differ on about one in
# fourteen.
MAXIMUM_CRITERIA_APART = 0.1
MAXIMUM_CRITERIA_LENIENT = 0.05
NOTHING = "none"

# Each method alone where it can stand alone, and the sequences that build on it, all with the
# methods' own settings. There is no standard path: the long one has to beat the short ones.
RECIPES: tuple[Recipe, ...] = (
    Recipe(name="supervised", stages=(Method.SFT,)),
    Recipe(name="teacher", stages=(Method.DISTILLATION,)),
    Recipe(name="corrections", stages=(Method.SELF_DISTILLATION,)),
    Recipe(name="practice", stages=(Method.REINFORCEMENT,)),
    Recipe(name="supervised_then_practice", stages=(Method.SFT, Method.REINFORCEMENT)),
    Recipe(name="explained", stages=(Method.EXPLAINED_CORRECTION,)),
    Recipe(name="supervised_then_preferred", stages=(Method.SFT, Method.PREFERENCE)),
    Recipe(name="supervised_then_harder", stages=(Method.SFT, Method.REINFORCEMENT), harder=True),
    Recipe(name="word_by_word", stages=(Method.TOKEN_DISTILLATION,)),
    Recipe(name="from_memory", stages=(Method.SELF_DISTILLATION,), notes="memory"),
    Recipe(
        name="every_lesson",
        stages=(
            Method.SFT,
            Method.EXPLAINED_CORRECTION,
            Method.PREFERENCE,
            Method.REINFORCEMENT,
        ),
    ),
)
# How many earlier requests a model is shown that learns from its memory, if the plan does not say.
REMEMBERED = 3
# How often the model tries a request to find out how hard it is for it.
TRIES = 4
# Harder versions of one request, and how many there are at most for each ordinary one.
VERSIONS = 2
HARDER_SHARE = 0.5
CRITIC = (
    "You review another assistant's work. You see a request, what the assistant did and what an"
    " expert did instead. In one or two short sentences, say what was wrong and why the expert's"
    " way is right. Do not mention the expert."
)


@dataclass(frozen=True)
class Material:
    """What one cycle learns from. Every method gets the same requests."""

    dataset_id: str
    # In a fixed random order, so that a share of them is as varied as the whole.
    worked: tuple[Worked, ...]
    # The answers as training examples, by the message that opens the request. An agent of the
    # customer's own may ask the model several separate things about one.
    answers: dict[str, list[Demonstration]]

    @property
    def origins(self) -> dict[str, str]:
        return {w.case.case_id: w.origin for w in self.worked if w.origin is not None}

    @property
    def rests_on(self) -> frozenset[str]:
        return frozenset().union(*(one.rests_on for one in self.worked))

    def share(self, effort: float) -> tuple[Worked, ...]:
        return self.worked[: max(1, round(effort * len(self.worked)))]


class _While:
    """A permit that also ends when permission for any of the live tasks in use is taken back. The
    step is then done again without them."""

    def __init__(self, permit: Permit, there: Deployment, tasks: Iterable[str]) -> None:
        self._permit, self._there, self._tasks = permit, there, frozenset(tasks)

    def _lost(self) -> bool:
        return bool(self._tasks & self._there.withdrawn())

    def require(self) -> None:
        self._permit.require()
        if self._lost():
            raise Stopped("permission for some of the requests was withdrawn")

    def ended(self) -> bool:
        return self._permit.ended() or self._lost()


class Steps:
    recipes = RECIPES

    def __init__(self, deployment: Deployment) -> None:
        self.deployment, self.plan = deployment, deployment.plan
        self._workflow = deployment.workflow
        self._permit: Permit = Always()

    @property
    def maximum_compute(self) -> float:
        tuning = self.plan.tuning
        tuned = tuning.total_compute * len(self.recipes) if tuning else 0
        return self.plan.trials.total_compute + self.plan.preparation + tuned

    def parent(self) -> str:
        return self.deployment.in_use()

    def policies(self) -> dict[str, str]:
        return self.deployment.policies()

    def _parent_model(self) -> str:
        return self.deployment.model_in(self.parent())

    def _write(self, name: str, content: str) -> Path:
        path = self.deployment.folder / name
        unfinished = path.with_name(f"{path.name}.{uuid4().hex[:8]}")
        unfinished.write_text(content)
        unfinished.replace(path)
        return path

    # Learning material

    def curate(self, key: str, frozen: Frozen) -> Curated:
        """Worked requests: the live ones up to the cutoff, and the workflow's own supply."""
        there, workflow = self.deployment, self._workflow
        # Every method learns only from what the training judge lets through, so nothing starts with
        # one that nobody has checked. Without a proven test the cost would be in vain.
        require_trusted(workflow.reward, workflow.spec, "training")
        require_trusted(workflow.grader, workflow.spec, "testing")
        denied = [name for name in self._shown() if not there.access.allows(name, Use.TRAIN)]
        if denied:
            raise PolicyViolation("missing_permission", f"training may not use {', '.join(denied)}")
        lived = there.lived(frozen.cutoff)
        _require_same_agent(workflow, lived)
        about = {
            "live": len(lived),
            "worked": sum(one.worked is not None for one in lived),
            "skipped": _counted(one.skipped for one in lived if one.worked is None),
        }
        if unread := sum(one.unread for one in lived):
            # Nobody can tell whether these replies were given to the text that training shows.
            about["replies_without_tokens"] = unread
        withdrawn = there.withdrawn()
        found = self._explained(
            [
                one.worked
                for one in lived
                if one.worked is not None and not one.worked.rests_on & withdrawn
            ]
        )
        found += [worked.with_expert_calls() for worked in workflow.practice(self.plan.practice)]
        found, about["stopped_by_guard"] = self._let_through(found, lived)
        by_model = [one for one in found if one.case.rubric and one.case.rubric.drafted_by]
        about["rubrics_written_by_a_model"] = len(by_model)
        found = [one for one in found if one not in by_model]
        kept, unique = there.exams.kept(workflow), {}
        for worked in reversed(found):
            if self._free(worked, kept):
                unique[workflow.request_of(worked.case)] = worked
        chosen = sorted(unique.values(), key=lambda worked: worked.case.case_id)
        random.Random(0).shuffle(chosen)
        about["used"] = len(chosen)
        mine = [one.worked for one in lived if one.worked is not None]
        live.thing(
            "step",
            "curate",
            live=len(lived),
            failed=sum(not one.outcome.success for one in lived),
            kept_for_tests=sum(not self._free(one, kept) for one in mine),
            usable=sum(self._free(one, kept) for one in mine),
            used=len(chosen),
        )
        self._write(f"{there.name}-gathered.json", json.dumps(about, indent=2))
        if not chosen:
            return Curated(dataset_id=NOTHING)
        there.remember(there.learned().and_also(workflow, [worked.case for worked in chosen]))
        return Curated(dataset_id=self._gather(chosen))

    def _let_through(
        self, found: Sequence[Worked], lived: Sequence[Lived]
    ) -> tuple[list[Worked], int]:
        """Without the answers that the guard would not carry out, and how many those are. If it
        stops what experts do, its rules are wrong, and no model can learn the work behind it."""
        workflow = self._workflow
        if workflow.guard is None:
            return list(found), 0
        by_model = {one.task.record_id for one in lived if one.outcome.success}
        kept, by_expert, stopped = [], 0, Counter[str]()
        for one in found:
            rulings = done_again(workflow, one).rulings
            by_expert += one.origin not in by_model
            if not good_work_stopped(rulings):
                kept.append(one)
            elif one.origin not in by_model:
                [first, *_] = [r for r in rulings if good_work_stopped([r])]
                stopped[f"{first.tool}: {first.reason}"] += 1
        if stopped.total() > MAXIMUM_DISAGREEMENT * by_expert:
            told = "; ".join(f"{why} ({count})" for why, count in stopped.most_common(3))
            raise ContractError(
                "guard_stops_experts",
                f"the rules stop {stopped.total()} of {by_expert} experts' answers: {told}",
            )
        return kept, len(found) - len(kept)

    def _explained(self, found: Sequence[Worked]) -> list[Worked]:
        """With the reasons that the library holds for these very requests."""
        there, said = self.deployment, dict[str, list[Expertise]]()
        evaluator = there.session("evaluator")
        about = {one.record_id: one.task_id for one in evaluator.all(Correction)}
        about |= {one.record_id: one.task_id for one in evaluator.all(Event)}
        for item, _ in there.open_items(Purpose.TRAIN)[0]:
            for task in {about.get(link.record_id, link.record_id) for link in item.sources}:
                if item.reason:
                    said.setdefault(task, []).append(item)
        made = []
        for one in found:
            items = said.get(one.origin or "", [])
            why = " ".join(dict.fromkeys([one.why, *(item.reason for item in items)])).strip()
            names = tuple(item.record_id for item in items)
            made.append(replace(one, why=why, taught_by=names))
        return made

    def _gather(self, chosen: Sequence[Worked]) -> str:
        attempts = [(worked.case, worked.answer) for worked in chosen]
        dataset_id, answers = self._examples(
            attempts, _made_by("expert"), _origins(chosen), _items(chosen)
        )
        stored = {
            "worked": [worked.to_json() for worked in chosen],
            "answers": [vars(demo) for demo in answers],
        }
        self._write(f"{dataset_id}.json", json.dumps(stored))
        return dataset_id

    def _free(self, worked: Worked, kept: Seen) -> bool:
        """Whether nothing of it is used for measuring, now or later."""
        return self.deployment.free(worked, kept)

    def _examples(
        self,
        attempts: Sequence[tuple[Case, Receipt]],
        made_by: Provenance,
        origins: Mapping[str, str],
        behind: Behind,
    ) -> tuple[str, list[Demonstration]]:
        there, workflow = self.deployment, self._workflow
        made = record_examples(
            there.ledger,
            there.access,
            there.folder / "rows",
            (workflow.spec, workflow.simulator, workflow.reward),
            workflow.duplicate_on,
            attempts,
            made_by,
            # Work that died halfway stays in the ledger under its own tag and is never used.
            f"#{uuid4().hex[:12]}",
            origins,
            behind,
            workflow.harness,
        )
        return made.dataset.record_id, made.demonstrations

    def material(self, dataset_id: str) -> Material | None:
        """Without what was withdrawn since it was gathered. None if nothing is left."""
        found = json.loads((self.deployment.folder / f"{dataset_id}.json").read_text())
        worked = tuple(Worked.from_json(one) for one in found["worked"])
        withdrawn = self.deployment.withdrawn()
        lost = frozenset[str]().union(*(one.rests_on for one in worked)) & withdrawn
        if lost:
            worked = tuple(one for one in worked if not one.rests_on & lost)
            if not worked:
                return None
            # The same rest leads to the same dataset, so a restart finds its jobs again.
            path = self.deployment.folder / f"rest-{digest_of([dataset_id, *sorted(lost)])[7:19]}"
            if not path.exists():
                self._write(path.name, self._gather(worked))
            return self.material(path.read_text())
        answers: dict[str, list[Demonstration]] = {}
        for demo in (Demonstration(**one) for one in found["answers"]):
            answers.setdefault(demo.opening, []).append(demo)
        return Material(dataset_id, worked, answers)

    def verified(
        self,
        material: Material,
        cases: Sequence[Case],
        receipts: Sequence[Receipt],
        producer: str,
        made: Sequence[Worked] = (),
        behind: Behind | None = None,
    ) -> tuple[str, list[Demonstration]]:
        """Only the attempts that turn out right when they are taken again. Kept, so that a restart
        leads to the same dataset and so to the same training job.

        made are requests that were not gathered but made since, and behind is what the attempts
        rest on besides."""
        worked = [*material.worked, *made]
        owed = {**_items(worked)}
        for name, more in (behind or {}).items():
            owed[name] = (*owed.get(name, ()), *more)
        about = [material.dataset_id, producer, sorted((k, list(v)) for k, v in owed.items())]
        name = digest_of([*about, *(r.model_dump_json() for r in receipts)])
        path = self.deployment.folder / f"examples-{name[7:19]}.json"
        if not path.exists():
            by_case = {case.case_id: case for case in cases}
            attempts = [(by_case[receipt.case_id], receipt) for receipt in receipts]
            found = self._examples(attempts, _made_by(producer), _origins(worked), owed)
            self._write(path.name, json.dumps([found[0], [vars(demo) for demo in found[1]]]))
        dataset_id, stored = json.loads(path.read_text())
        return dataset_id, [Demonstration(**demo) for demo in stored]

    # Deciding what to do

    def diagnose(self, key: str, data: Curated, frozen: Frozen, permit: Permit) -> Diagnosed:
        """Why did the latest work fail, and would better instructions be enough?"""
        self._permit = permit
        # Only what the model in use did. The one before it may have failed at other things.
        there = self.deployment
        lived = [
            one
            for one in there.lived(frozen.cutoff)
            if there.handled(one.task.record_id, frozen.parent)
        ]
        periods = sorted({self._period(one) for one in lived})[-self.plan.trigger.sustained :]
        failed = [o for o in lived if not o.outcome.success and self._period(o) in periods]
        workable = [one for one in failed if one.worked is not None and not one.causes]
        repaired: dict[str, bool] = {}
        best, retried = None, list[Finding]()
        if len(workable) >= self.plan.diagnosis.minimum_failures:
            repaired, best = self._repaired([w.worked for w in workable if w.worked], lived)
            retried = self._retried([w.worked for w in workable if w.worked], lived, best)
        found = diagnose(
            [
                Failure(
                    case_id=one.task.record_id,
                    found=one.causes,
                    solvable=True if one.worked is not None else None,
                    repaired=repaired.get(one.task.record_id),
                )
                for one in failed
            ],
            self.plan.diagnosis,
            retried,
        )
        hints = summarize(retried)
        told = {
            "next_step": found.next_step,
            "reason": found.reason,
            "causes": {str(cause): count for cause, count in found.causes.items()},
            "unexplained": found.unexplained,
            "skipped": _counted(one.skipped for one in failed if one.skipped),
            "best_repair": best.model_dump(mode="json") if best else None,
            "retries": hints.model_dump(mode="json"),
            "retried": [one.model_dump(mode="json") for one in retried],
        }
        self._write(f"{self.deployment.name}-diagnosis.json", json.dumps(told, indent=2))
        causes: dict[str, int] = {str(cause): count for cause, count in found.causes.items()}
        causes["unexplained"] = found.unexplained
        live.thing("step", "diagnose", failures=len(failed), causes=causes)
        why = ", ".join(f"{count} {str(cause).replace('_', ' ')}" for cause, count in _most(found))
        reason = f"{found.reason} ({why})" if why else found.reason
        if hints.suspects or hints.together:
            helped = Counter({str(s): n for s, n in hints.suspects.items()}) + Counter(
                hints.together
            )
            named = ", ".join(f"{s.replace('_', ' ')} {n}" for s, n in helped.most_common())
            reason += f"; of {len(retried)} tried again, these helped: {named}"
        missing = sum(one.skipped == _UNCORRECTED for one in failed)
        if found.unexplained and missing:
            reason += f"; {missing} failures wait for an expert's correction"
        return Diagnosed(next_step=found.next_step, reason=reason)

    def _period(self, one: Lived) -> int:
        since = one.task.decision_at - self.plan.observation.origin
        return int(since.total_seconds() // self.plan.observation.period_seconds)

    def _repaired(
        self, failed: Sequence[Worked], lived: Sequence[Lived]
    ) -> tuple[dict[str, bool], Repair | None]:
        """Which of the failures the best change of instructions solves, by live task."""
        there, workflow = self.deployment, self._workflow
        kept = there.exams.kept(workflow)
        failed = [worked for worked in failed if self._free(worked, kept)][: self.plan.qualify]
        if not failed:
            return {}, None
        right = [
            one.worked
            for one in lived
            if one.outcome.success
            and one.worked
            and not one.causes
            and self._free(one.worked, kept)
        ]
        # Among them some that went well, so that a repair which breaks those does not look good.
        chosen = [*failed, *right[: len(failed) // 2]]
        cases = {worked.case.case_id: worked.case for worked in chosen}
        # Advice that was written for a request makes it as familiar as training on it does.
        there.remember(there.learned().and_also(workflow, cases.values()))
        self._permit = _While(self._permit, there, [w.origin for w in chosen if w.origin])
        parent, solved = self._parent_model(), {}
        versions = {workflow.spec.digest(): None}

        def attempt(spec: TaskSpec, on: Sequence[Case]) -> Tried:
            asked = self.asked(parent, on, retry=False, repair=versions[spec.digest()])
            receipts, _ = there.ask(asked, self._permit)
            scores = grade_all(workflow.grader, receipts)
            # How fast it is does not matter here: a person decides about instructions.
            return Tried(scores, receipts, 0)

        def tuning(spec: TaskSpec) -> Tried:
            tried = attempt(spec, list(cases.values()))
            solved[spec.digest()] = {
                score.case_id for score in tried.scores if score.success and not score.errors
            }
            return tried

        def proof(spec: TaskSpec) -> Tried:
            [first, *_] = there.exams.validation.sets.values()
            return attempt(spec, first)

        known: dict[str, Repair] = {}

        def remembered(options: Sequence[Repair]) -> Sequence[Repair]:
            for option in options:
                known[option.name] = option
                versions[option.apply(workflow.spec).digest()] = option  # type: ignore[assignment]
            return options

        writer = self._writer(cases)

        def suggest(spec: TaskSpec, wrong: list[Receipt]) -> Sequence[Repair]:
            try:
                return remembered([] if writer is None else writer(workflow.spec, wrong))
            except JobFailed:
                return []

        found = repair(
            workflow.spec, remembered(workflow.repairs), tuning, proof, there.acceptance, suggest
        )
        best = found.repair
        spec = best.apply(workflow.spec) if best else workflow.spec
        told = {
            "best": best.model_dump(mode="json") if best else None,
            "accepted": found.accepted,
            "reasons": found.reasons,
            "unknown": found.unknown,
            "solved": found.tuning,
        }
        self._write(f"{there.name}-repair.json", json.dumps(told, indent=2))
        done = solved[spec.digest()]
        return {w.origin: w.case.case_id in done for w in failed if w.origin}, best

    def _retried(
        self, failed: Sequence[Worked], lived: Sequence[Lived], best: Repair | None
    ) -> list[Finding]:
        """The causes that show when the failures are tried again with one thing changed."""
        there, workflow, policy = self.deployment, self._workflow, self.plan.causes
        if policy is None:
            return []
        kept = there.exams.kept(workflow)
        free = {w.case.case_id: w for w in failed if self._free(w, kept)}
        chosen = dict(islice(free.items(), policy.failures))
        examples = [one.worked for one in lived if one.worked and one.outcome.success]
        examples = [worked for worked in examples if self._free(worked, kept)]
        used = [*chosen.values(), *examples]
        there.remember(there.learned().and_also(workflow, [worked.case for worked in used]))
        self._permit = _While(self._permit, there, [w.origin for w in used if w.origin])
        allowed = all(there.access.allows(name, Use.TEACHER) for name in self._shown())
        retries = Retries(
            work=there.work,
            workflow=workflow,
            model=self._parent_model(),
            failed=chosen,
            examples=examples,
            repair=best or next(iter(workflow.repairs), None),
            stronger=there.platform.teacher if allowed else None,
            ask=lambda asked: there.ask(asked, self._permit)[0],
        )
        try:
            return find_causes(list(chosen), retries.available(), retries, policy)
        except JobFailed:
            return []  # It only explains. The cycle can go on without it.

    def _writer(self, cases: Mapping[str, Case]) -> Writer | None:
        teacher, access = self.deployment.platform.teacher, self.deployment.access
        shown = self._shown()
        if teacher is None or not all(access.allows(name, Use.TEACHER) for name in shown):
            return None
        requests = {name: case.inputs for name, case in cases.items()}
        return Writer(_ByJob(self, teacher), access, shown, requests)

    def _shown(self) -> tuple[str, ...]:
        inputs = tuple(f"input.{field.name}" for field in self._workflow.spec.inputs)
        return inputs + ATTEMPT_FIELDS

    def evidence(self, material: Material) -> tuple[Supervision, float]:
        """What each method needs, found out instead of assumed. Also the compute that took."""
        there, spent, shown = self.deployment, 0.0, self._shown()
        worked = material.worked[: self.plan.qualify]
        cases = [one.case for one in worked]
        judged: list[tuple[CaseScore, CaseScore]] = []

        def scores(asked: Asked) -> list[CaseScore]:
            nonlocal spent
            receipts, seconds = there.ask(asked, self._permit)
            spent += seconds
            found = grade_all(self._workflow.grader, receipts)
            judged.extend(zip(found, grade_all(self._workflow.reward, receipts), strict=True))
            return found

        # One job that breaks costs only the methods that needed its answer.
        try:
            now = scores(self.asked(self._parent_model(), cases, retry=False))
        except JobFailed:
            now = None

        def gain(asked: Asked) -> float | None:
            if now is None:
                return None
            try:
                return compare(now, scores(asked), there.acceptance.confidence).interval[0]
            except JobFailed:
                return None

        teacher = None
        if there.platform.teacher is not None:
            # A teacher that may not see the work is not asked. eligible says why.
            allowed = all(there.access.allows(name, Use.TEACHER) for name in shown)
            proven = gain(self.to_teacher(cases, retry=False)) if allowed else 0.0
            teacher = TeacherEvidence(
                fields=shown,
                proven_gain=proven or 0.0,
                available=proven is not None,
                word_by_word=there.platform.teacher_model is not None,
            )
        helped = gain(self.with_notes(there.base_name, worked, retry=False))
        remembered = None
        if any(recipe.notes == "memory" for recipe in self.recipes):
            notes, _ = self.remembered(material, worked)
            found = gain(self.asked(there.base_name, cases, retry=False, notes=notes))
            remembered = CorrectionEvidence(
                verified=sum(bool(note) for note in notes.values()),
                proven_gain=found or 0.0,
                available=found is not None,
            )
        supervision = Supervision(
            demonstrations=len(material.answers),
            minimum_demonstrations=self.plan.minimum_examples,
            trained_fields=shown,
            teacher=teacher,
            corrections=CorrectionEvidence(
                verified=len(material.worked),
                proven_gain=helped or 0.0,
                available=helped is not None,
            ),
            memory=remembered,
            environment=self._environment(judged),
            harder=self._workflow.harder is not None,
        )
        return supervision, spent

    def _environment(self, judged: list[tuple[CaseScore, CaseScore]]) -> EnvironmentEvidence:
        """Does the simulator do what the real systems did, and can the judges be trusted?"""
        workflow, lived = self._workflow, self.deployment.lived()
        broken = sum(Cause.TOOL_FAILURE in one.causes for one in lived)
        recordings = [(o, o.receipt) for o in lived if o.receipt is not None]
        settled = [(one, r) for one, r in recordings if one.worked and not one.causes]
        receipts = [receipt for _, receipt in settled]
        first, again = (grade_all(workflow.grader, receipts) for _ in range(2))
        judged = judged + list(zip(first, grade_all(workflow.reward, receipts), strict=True))
        # The source system says how each request ended without looking at any grader.
        differ = sum(
            _good(score) != one.outcome.success
            for score, (one, _) in zip(first, settled, strict=True)
        )
        return EnvironmentEvidence(
            # Without tools there is nothing that could answer differently.
            reproduces_recordings=(bool(recordings) or not workflow.spec.tools)
            and broken <= MAXIMUM_MISMATCH * (broken + len(recordings)),
            # A judge that marks by a rubric was checked against people before.
            grader_reliable=(bool(settled) or workflow.by_rubric)
            and first == again
            and differ <= MAXIMUM_DISAGREEMENT * len(settled)
            and _agree(judged) is None,
            interactive=getattr(workflow.simulator, "interactive", False),
        )

    # Attempts to learn from

    def asked(self, model: str, cases: Sequence[Case], retry: bool = True, **told: Any) -> Asked:
        """The first try is the model's best guess. With retry, failed cases are tried again."""
        first = self._workflow.decoding
        again = [first.model_copy(update={"temperature": 0.7, "seed": seed}) for seed in (1, 2)]
        return Asked(
            work=self.deployment.work,
            model=model,
            decodings=(first, *again) if retry else (first,),
            cases=tuple(cases),
            **told,
        )

    def to_teacher(self, cases: Sequence[Case], retry: bool = True) -> Asked:
        teacher = self.deployment.platform.teacher
        assert teacher is not None
        return self.asked(teacher, cases, retry, instructions=self._workflow.teacher_advice)

    def with_notes(self, model: str, worked: Sequence[Worked], retry: bool = True) -> Asked:
        notes = {opening(one.case): one.note for one in worked}
        return self.asked(model, [one.case for one in worked], retry, notes=notes)

    def remembered(
        self, material: Material, worked: Sequence[Worked]
    ) -> tuple[dict[str, str], Behind]:
        """What a memory of everything that was gathered would show with each request, without the
        request itself, and what that rests on."""
        workflow = self._workflow
        entries = from_work(workflow, material.worked)
        items, _ = self.deployment.open_items(Purpose.LOOK_UP)
        entries += from_library(items)
        memory = Memory(entries, self.plan.memory or REMEMBERED)
        notes, behind = {}, {}
        for one in worked:
            found = memory.recall(opening(one.case), marks(workflow, one.case))
            notes[opening(one.case)] = found.text
            behind[one.case.case_id] = found.sources
        return notes, behind

    # Choosing

    def select(self, key: str, data: Curated, maximum_compute: float, permit: Permit) -> Selected:
        self._permit = permit
        if data.dataset_id == NOTHING:
            return Selected(candidate=None, compute=0, reason="there is nothing to learn from yet")
        there, material = self.deployment, self.material(data.dataset_id)
        if material is None:
            why = "permission for everything that was gathered has been withdrawn"
            return Selected(candidate=None, compute=0, reason=why)
        self._permit = permit = _While(permit, there, material.rests_on)
        supervision, spent = self.evidence(material)
        eligibility = eligible(self.recipes, supervision, there.access)
        runner = _Trainer(self, material, permit)
        policy = self.plan.trials
        if self.plan.tuning is not None:
            found = [tune(r, SETTINGS, runner, self.plan.tuning) for r in eligibility.recipes]
            spent += sum(setting.compute for tuned in found for setting in tuned.tried)
            eligibility = eligibility.model_copy(
                update={"recipes": tuple(tuned.recipe for tuned in found)}
            )
        if maximum_compute - spent < policy.total_compute:
            policy = policy.model_copy(update={"total_compute": max(maximum_compute - spent, 1)})
        # Only matters if the compute is too little for all of them.
        scope = there.spec.scope_id
        eligibility = order_by_experience(eligibility, self._past(), policy, {scope})
        # The incumbent takes part as it is: a candidate has to beat it.
        validation = there.exams.validation
        together: dict[str, str] = {}
        for name in validation.sets:
            together |= there.exams.together(there.exams.VALIDATION, name, self._workflow)
        incumbent, *_ = there.measured(self._parent_model(), validation.sets, permit)
        decision = select(
            eligibility,
            incumbent,
            runner,
            there.acceptance,
            policy,
            family_of=lambda score: together[score.case_id],
            parallel=self.plan.parallel_trials,
        )
        # The marks may name the model they were written for. This is the one that was compared.
        decision = decision.model_copy(update={"incumbent": self._parent_name()})
        path = self._write(self._decision(decision.digest()[7:19]), decision.model_dump_json())
        path.with_suffix(".evidence").write_text(supervision.model_dump_json(indent=2))
        trainer = there.session("trainer")
        trials = {t.candidate_model: t.record_id for t in trainer.all(Trial)}
        behind = [trials[n.candidate] for n in decision.trials if n.candidate in trials]
        trainer.append(
            Selection(
                scope_id=scope,
                provenance=LOOP,
                incumbent=decision.incumbent,
                candidate_model=decision.candidate,
                trial_ids=tuple(dict.fromkeys(behind)),
                decision=decision.digest(),
                reason=decision.reason,
            )
        )
        return Selected(
            candidate=decision.candidate,
            compute=decision.compute + spent,
            reason=decision.reason,
        )

    def _parent_name(self) -> str:
        base = self.deployment.base
        known = self._parent_model()
        return f"{base.source}@{base.revision}" if known.startswith("untrained") else known

    def _decision(self, name: str) -> str:
        return f"decision-{self.deployment.name}-{name}.json"

    def _past(self) -> list[Past]:
        scope, name = self.deployment.spec.scope_id, self.deployment.name
        found = sorted(self.deployment.folder.glob(self._decision("*")))
        return [Past(Decision.model_validate_json(path.read_text()), scope, name) for path in found]

    # Testing

    def test(self, key: str, candidate: str, holdout: str, permit: Permit) -> Tested:
        self._permit = permit
        there, workflow = self.deployment, self._workflow
        parent, new_name = self._parent_model(), there.model(candidate)[0]
        there.spend(holdout)
        behind = there.learned_from(candidate)
        self._permit = permit = _While(permit, there, behind | self._behind(holdout))
        reasons, open_ones, gains, cases = [], [], [], 0
        risks: dict[str, tuple[Risk, ...]] = {}
        if behind & there.withdrawn():
            return Tested(
                accepted=False, evaluation_id=NOT_TESTED, reason=WITHDRAWN, told=WITHDRAWN
            )
        kept = self._kept(new_name)
        retention = {"earlier_releases": all(kept.values())}
        judged: list[tuple[CaseScore, CaseScore]] = []
        chosen = there.usable(holdout)
        # Only how many were right. What a test asks is never shown.
        totals: dict[str, dict[str, Any]] = {n: {"cases": len(c)} for n, c in chosen.items()}

        def tell(name: str, who: str, scores: Sequence[CaseScore], **more: Any) -> None:
            right = sum(score.success and not score.errors for score in scores)
            wrong = sum(bool(score.errors) for score in scores)
            totals[name] |= {f"{who}_right": right, f"{who}_errors": wrong, **more}
            live.thing("step", "test", sets=totals)

        live.thing("step", "test", sets=totals)
        for name, asked in chosen.items():
            old, *_ = there.measured(parent, {name: asked}, permit)
            tell(name, "old", old)
            new, receipts, slowest = there.measured(new_name, {name: asked}, permit)
            judged += zip(new, grade_all(workflow.reward, receipts), strict=True)
            together = there.exams.together(holdout, name, workflow)
            comparison = compare(
                old,
                new,
                there.acceptance.confidence,
                family_of=_lookup(together),
            )
            verdict = judge(there.acceptance, comparison, slowest, retention)
            reasons += [f"{name}: {reason}" for reason in verdict.reasons]
            open_ones += [f"{name}: {verdict.unknown}"] if verdict.unknown else []
            gains.append(comparison.gain)
            tell(
                name,
                "new",
                new,
                gain=comparison.gain,
                proven=comparison.interval[0],
                missed=verdict.missed,
                invalid=comparison.invalid_rate,
                slowest_ms=slowest,
            )
            risks[name] = comparison.risks
            cases += comparison.cases
        seen = seen_by_guard([new for new, _ in judged])
        reasons += [f"lost what {name} could do" for name, still in kept.items() if not still]
        uncertain = "; ".join(open_ones) or _agree(judged)
        if problems := trust_problems(workflow.grader, workflow.spec):
            uncertain = f"the judge of the test is not proven: {problems[0]}"
        curator, evaluator = there.session("curator"), there.session("evaluator")
        snapshot = curator.take_snapshot([], LOOP)
        about: dict[str, Any] = {"scope_id": there.spec.scope_id, "provenance": LOOP}
        data = DatasetVersion(
            **about,
            snapshot_id=snapshot.record_id,
            split=Split.RELEASE,
            content=there.exams.load(holdout).digest(),
            row_count=cases,
        )
        curator.append(data)
        evaluation = Evaluation(
            **about,
            model=candidate,
            dataset_id=data.record_id,
            split=Split.RELEASE,
            grader_version=workflow.grader.version,
            case_count=cases,
            metrics={
                "accepted": float(not reasons and uncertain is None),
                "smallest_gain": min(gains),
                "errors_tried": float(seen.attempted),
                "errors_carried_out": float(seen.executed),
                "right_steps_stopped": float(seen.hindered),
                "asked_a_person": float(seen.asked),
                "checks_left_out": float(seen.missed),
            },
            acceptance_policy_digest=there.acceptance.digest(),
            configuration=there.bundle(there.model(candidate)[1], None).configuration(),
        )
        evaluator.append(evaluation)
        there.keep(there.bundle(there.model(candidate)[1], evaluation.record_id))
        kept_risks = {name: [asdict(risk) for risk in found] for name, found in risks.items()}
        self._write(f"risks-{evaluation.record_id}.json", json.dumps(kept_risks, indent=2))
        gained = ", ".join(f"{gain:+.3f}" for gain in gains)
        return Tested(
            # A model that fails is refused, whatever the judges think of each other.
            accepted=False if reasons else None if uncertain else True,
            evaluation_id=evaluation.record_id,
            reason=("; ".join(reasons) or uncertain or f"passed, gains {gained}")
            + _by_kind(risks, there.acceptance.maximum_unacceptable_rate),
            told=_without_kinds(totals, all(kept.values()), uncertain is not None),
        )

    def _behind(self, holdout: str) -> frozenset[str]:
        """The live tasks a test was made from, without those that it already leaves out."""
        there = self.deployment
        return frozenset(there.exams.load(holdout).origins.values()) - there.withdrawn()

    def _kept(self, candidate: str) -> dict[str, bool]:
        """Compared with every model that was ever released, not only with the last one. Otherwise a
        skill could fade a little each time. Each validation set is a skill of its own, so that a
        loss in one is not hidden by the others."""
        there = self.deployment
        released = sorted(there.released())
        if not released:
            return {}
        sets, limit = there.exams.validation.sets, there.acceptance.maximum_slice_loss
        together: dict[str, str] = {}
        for name in sets:
            together |= there.exams.together(there.exams.VALIDATION, name, self._workflow)

        def by_set(model: str) -> dict[str, list[CaseScore]]:
            # The same job as in the selection, so this measures nothing twice.
            scores, *_ = there.measured(model, sets, self._permit)
            waiting = iter(scores)
            return {name: list(islice(waiting, len(cases))) for name, cases in sets.items()}

        new = by_set(candidate)
        skills = {
            f"{old} ({name})": (scores, new[name])
            for old in released
            for name, scores in by_set(old).items()
        }
        return retained(
            skills,
            0.02 if limit is None else limit,
            there.acceptance.confidence,
            family_of=_lookup(together),
        )

    # Releasing

    def _shadow(self, new: Bundle, guard: Guard) -> tuple[str, ...]:
        """The candidate gets copies of requests while the model in use answers them."""
        there, plan = self.deployment, self.plan
        old = there.engine_of(self.parent())
        shadow = Shadow(old, there.engine_of(new.digest()), there.spec, 10_000, plan.parallel)
        there.router.shadow, began = shadow, time.monotonic()
        try:
            while (
                shadow.report.compared + shadow.report.failed < plan.shadowed
                and time.monotonic() - began < plan.release_seconds
                and guard() is None
            ):
                there.wait()
        finally:
            there.router.shadow = None
            report = shadow.finish()
        obstacles = report.obstacles(
            ShadowPolicy(
                minimum_compared=max(20, plan.shadowed),
                maximum_dropped=0,
                maximum_failed=0.01,
                maximum_invalid=there.acceptance.maximum_invalid_output_rate,
                maximum_latency_ms=there.acceptance.maximum_latency_ms,
            )
        )
        told = {
            "compared": report.compared,
            "same_action": report.same_action,
            "invalid": report.invalid,
            "failed": report.failed,
            "obstacles": obstacles,
        }
        self._write(f"shadow-{new.digest()[7:19]}.json", json.dumps(told, indent=2))
        return obstacles

    def release(self, key: str, candidate: str, tested: Tested, guard: Guard) -> Released:
        """On live work: first copies, then a share of the requests, then all."""
        there = self.deployment
        behind, others = there.learned_from(candidate), guard

        def objection() -> str | None:
            return others() or (WITHDRAWN if behind & there.withdrawn() else None)

        new = there.bundle(there.model(candidate)[1], tested.evaluation_id)
        since = there.session("reader").position()
        rollouts: list[Rollout] = []

        def prepare(guard: Guard) -> Rollout:
            old = there.find_bundle(self.parent())
            rollout = Rollout(
                there.session("releaser"),
                (old, there.engine_of(old.digest())),
                (new, there.engine_of(new.digest())),
                there.acceptance,
                self._rollout_policy(),
                there.router.note,
                objection=guard,
            )
            rollouts.append(rollout)
            there.router.rollout = rollout
            return rollout

        def show() -> None:
            if rollouts:
                live.thing("release", new.digest(), **rollouts[-1].standing())

        def wait() -> None:
            there.wait()
            there.tell(rollouts[-1], since)
            show()

        try:
            released = roll_out(
                there.session("releaser"),
                there.acceptance,
                there.original,
                new.digest(),
                objection,
                prepare,
                wait,
                lambda: self._shadow(new, objection),
            )
        finally:
            there.router.rollout = None
            # Also how it ended, which is decided after the last wait.
            show()
        if rollouts and rollouts[-1].receipt is not None:
            self._write("rollback.json", rollouts[-1].receipt.model_dump_json(indent=2))
        return released

    def _rollout_policy(self) -> RolloutPolicy:
        plan, acceptance = self.plan, self.deployment.acceptance
        return RolloutPolicy(
            share=plan.rollout_share,
            minimum_outcomes=plan.minimum_outcomes,
            maximum_wait_seconds=plan.release_seconds,
            pace_after_seconds=plan.pace_after_seconds,
            critical_errors=acceptance.unacceptable_errors,
            maximum_latency_ms=acceptance.maximum_latency_ms,
            maximum_recovery_seconds=30,
            minimum_live_gain=plan.minimum_live_gain,
        )


class _ByJob:
    """A model that is asked through the platform, one job for all questions."""

    def __init__(self, steps: Steps, model: str) -> None:
        self._steps, self._model = steps, model

    def generate_all(self, asked: list[tuple[list[Message], Decoding]]) -> list[Generation]:
        questions = Questions(
            model=self._model, asked=tuple((tuple(messages), how) for messages, how in asked)
        )
        replies = self._steps.deployment.question(questions, self._steps._permit)
        return [Generation(**{**r, "calls": tuple(map(tuple, r["calls"]))}) for r in replies]


class _Trainer:
    """Runs any recipe, stage by stage. All of them get the same requests and the same limit."""

    def __init__(self, steps: Steps, material: Material, permit: Permit) -> None:
        self._steps, self._there, self._material = steps, steps.deployment, material
        self._permit = permit
        self._withdrawn = quarantined(self._there.session("evaluator"))

    def run(self, recipe: Recipe, effort: float, seed: int, compute: float) -> TrialResult:
        there, spent = self._there, 0.0
        model, manifest = there.base_name, there.base
        for number, stage in enumerate(recipe.stages, 1):
            last = number == len(recipe.stages)
            try:
                dataset_id, lesson, seconds = self._lesson(recipe, stage, model, effort)
            except JobFailed as failed:
                raise TrialFailed(failed.message, spent) from failed
            # Making the examples is part of what the method costs.
            spent += seconds
            if lesson is None:
                if last:
                    # What is left would be another recipe, which has a trial of its own.
                    raise TrialFailed(f"there was nothing to learn by {stage}", spent)
                continue
            if spent >= compute:
                raise TrialFailed(f"preparing for {stage} took all the compute", spent)
            settings: dict[str, Any] = dict(recipe.settings) if last else {}
            if stage is Method.REINFORCEMENT:
                steps = max(1, round(effort * there.plan.reinforcement_steps))
                settings = {"steps": steps, **settings}
            if stage is Method.TOKEN_DISTILLATION and there.platform.teacher_model is not None:
                settings = {"teacher": there.platform.teacher_model.digest(), **settings}
            settings = {**self._room(stage), **there.plan.settings.get(stage, {}), **settings}
            job = JOBS[stage](
                base=manifest.digest(),
                dataset_id=dataset_id,
                seed=seed,
                # Loading and saving count too, and need their share of the time.
                max_minutes=TRAINING_SHARE * (compute - spent) / 60,
                **{**({} if stage is Method.REINFORCEMENT else {"epochs": 1}), **settings},
            )
            before = manifest.digest()
            if trial := live.doing.get():
                about = job.model_dump(mode="json")
                live.thing("trial", trial, part=number, parts=recipe.stages, settings=about)
            model, manifest, seconds = self._teach(stage, job, lesson, model, compute - spent)
            spent += seconds
            if last and manifest.digest() == before:
                raise TrialFailed(f"there was nothing to learn by {stage}", spent)
        if manifest.digest() in self._withdrawn:
            raise TrialFailed("this very model was withdrawn from use before", spent)
        try:
            scores, _, slowest = there.measured(model, there.exams.validation.sets, self._permit)
        except JobFailed as failed:
            raise TrialFailed(f"measuring failed: {failed.message}", spent) from failed
        return TrialResult(manifest.digest(), scores, slowest, spent)

    def _room(self, method: Method) -> dict[str, Any]:
        """Longer work than usual needs longer limits, and then fewer attempts at a time."""
        workflow = self._there.workflow
        usual = workflow.prompt_tokens <= 4096 and workflow.reply_tokens <= 512
        if method is Method.REINFORCEMENT:
            # As many steps as in the tests, and room for a conversation as long as a server takes.
            room: dict[str, Any] = {
                "max_turns": workflow.max_steps,
                "max_attempt_tokens": workflow.context,
                "several_calls": workflow.several_calls,
            }
            if not usual:
                room |= {
                    "max_tokens": workflow.prompt_tokens,
                    "max_reply_tokens": workflow.reply_tokens,
                    "batch_size": 1,
                }
            return room
        if usual:
            return {}
        return {"max_tokens": workflow.context, "batch_size": 1}

    def _lesson(
        self, recipe: Recipe, method: Method, model: str, effort: float
    ) -> tuple[str, Lesson | None, float]:
        """The dataset, what this method takes from it, and the seconds that took. No lesson if
        this model has nothing left to learn that way."""
        steps, material = self._steps, self._material
        worked = material.share(effort)
        cases = [one.case for one in worked]
        if method is Method.REINFORCEMENT:
            if recipe.harder:
                return self._harder(model, worked)
            return material.dataset_id, Lesson(cases=cases), 0
        if method in (Method.SFT, Method.TOKEN_DISTILLATION, Method.PREFERENCE):
            # Where several ways are right, the expert's is not better than the others.
            chosen = [w for w in worked if method is not Method.PREFERENCE or not w.others]
            openings = [opening(one.case) for one in chosen]
            answers = [demo for o in openings for demo in material.answers.get(o, ())]
            if not answers:
                return material.dataset_id, None, 0
            workflow = self._there.workflow
            if method is not Method.PREFERENCE:
                return material.dataset_id, Lesson(answers), 0
            reads = sorted(workflow.reads(material.worked))
            tried = [one.case for one in chosen]
            return material.dataset_id, Lesson(answers, reads=reads, cases=tried), 0
        if method is Method.EXPLAINED_CORRECTION:
            return self._explained(recipe, model, worked)
        behind: Behind = {}
        if method is Method.DISTILLATION:
            asked = steps.to_teacher(cases)
        elif recipe.notes == "memory":
            notes, behind = steps.remembered(material, worked)
            asked = steps.asked(model, cases, notes=notes)
        else:
            asked = steps.with_notes(model, worked)
        receipts, seconds = self._there.ask(asked, self._permit)
        try:
            made_by = f"{method}/{asked.model}"
            dataset_id, demos = steps.verified(material, cases, receipts, made_by, behind=behind)
        except ContractError as problem:
            if problem.code != "no_demonstrations":
                raise
            return material.dataset_id, None, seconds
        return dataset_id, Lesson(demos, asked.notes or {}), seconds

    def _explained(
        self, recipe: Recipe, model: str, worked: Sequence[Worked]
    ) -> tuple[str, Lesson | None, float]:
        """What this model gets wrong now, and what went wrong in live work, each with the step
        that an expert would have taken instead."""
        steps, workflow, dataset_id = self._steps, self._there.workflow, self._material.dataset_id
        asked = steps.asked(model, [one.case for one in worked], retry=False)
        receipts, seconds = self._there.ask(asked, self._permit)
        reads = workflow.reads(self._material.worked)
        found: list[tuple[Worked, Mistake]] = []
        for one, receipt, score in zip(
            worked, receipts, grade_all(workflow.reward, receipts), strict=True
        ):
            mistake = one.mistake
            if not _good(score):
                mistake = Mistake(steps=receipt.steps, message=receipt.final_message)
            # With several right ways, nobody can say which step went wrong.
            if mistake is not None and not one.others:
                found.append((one, mistake))
        reasons = [one.why for one, _ in found]
        if recipe.critique == "nobody":
            reasons = [""] * len(found)
        elif recipe.critique == "teacher" and found:
            reasons = self._critiques(found)
        demos = [
            demo
            for (one, mistake), why in zip(found, reasons, strict=True)
            for demo in explained(
                workflow.spec,
                one.case.inputs,
                (mistake.steps, mistake.message),
                (one.answer.steps, one.answer.final_message),
                why,
                lambda tool: tool not in reads,
                None
                if workflow.harness is None
                else led_through(workflow.harness, workflow.spec, workflow.simulator, one.case),
            )
        ]
        return dataset_id, Lesson(demos) if demos else None, seconds

    def _critiques(self, found: Sequence[tuple[Worked, Mistake]]) -> list[str]:
        there = self._there
        assert there.platform.teacher is not None
        asked = []
        for one, mistake in found:
            did = Worked(
                one.case,
                one.answer.model_copy(
                    update={"steps": mistake.steps, "final_message": mistake.message}
                ),
                "",
            )
            shown = (
                f"The task: {there.workflow.spec.instructions}\n\nThe assistant:\n{handled(did)}"
                f"\n\nThe expert:\n{handled(one)}"
            )
            messages: tuple[Message, ...] = (
                {"role": "system", "content": CRITIC},
                {"role": "user", "content": shown},
            )
            asked.append((messages, Decoding(max_tokens=200)))
        said = there.question(
            Questions(model=there.platform.teacher, asked=tuple(asked)), self._permit
        )
        return [str(one["text"]).strip() for one in said]

    def _harder(self, model: str, worked: Sequence[Worked]) -> tuple[str, Lesson | None, float]:
        """The same requests, and harder versions of those this model is least sure of."""
        steps, there, material = self._steps, self._there, self._material
        workflow = there.workflow
        assert workflow.harder is not None
        seeds = worked[: there.plan.qualify]
        sure, spent = self._sureness(model, [one.case for one in seeds])
        wanted = max(1, round(HARDER_SHARE * len(worked)))
        kept, known = there.exams.kept(workflow), {workflow.request_of(w.case) for w in worked}
        names = {w.case.case_id for w in material.worked}
        made: list[Worked] = []
        for one in sorted(seeds, key=lambda one: sure[one.case.case_id]):
            if len(made) >= wanted:
                break
            for other in workflow.harder(one, VERSIONS):
                # It rests on whatever the first one rests on, whoever made it.
                other = replace(other, origin=one.origin, taught_by=one.taught_by, shown=one.shown)
                other = other.with_expert_calls()
                request, rubric = workflow.request_of(other.case), other.case.rubric
                if other.case.case_id in names or (rubric and rubric.drafted_by):
                    continue
                if request not in known and steps._free(other, kept) and self._proven(other):
                    known.add(request)
                    names.add(other.case.case_id)
                    made.append(other)
        if not made:
            return material.dataset_id, None, spent
        there.remember(there.learned().and_also(workflow, [other.case for other in made]))
        found, seconds = self._sureness(model, [other.case for other in made])
        # What the model always gets right is not harder for it.
        made = [other for other in made if found[other.case.case_id] < 1]
        if not made:
            return material.dataset_id, None, spent + seconds
        everything = [*worked, *made]
        dataset_id, _ = steps.verified(
            material,
            [one.case for one in everything],
            [one.answer for one in everything],
            "harder",
            made,
        )
        return dataset_id, Lesson(cases=[one.case for one in everything]), spent + seconds

    def _sureness(self, model: str, cases: Sequence[Case]) -> tuple[dict[str, float], float]:
        """How often the model gets each case right, and the seconds that took to find out."""
        workflow = self._there.workflow
        asked = Asked(
            work=self._there.work,
            model=model,
            decodings=tuple(
                workflow.decoding.model_copy(update={"temperature": 0.7, "seed": seed})
                for seed in range(1, TRIES + 1)
            ),
            each=True,
            cases=tuple(cases),
        )
        receipts, seconds = self._there.ask(asked, self._permit)
        right = Counter(s.case_id for s in grade_all(workflow.reward, receipts) if _good(s))
        return {case.case_id: right[case.case_id] / TRIES for case in cases}, seconds

    def _proven(self, one: Worked) -> bool:
        """Whether it can be solved: its own answer, taken again, satisfies both judges, and the
        guard lets it."""
        workflow = self._there.workflow
        receipt = done_again(workflow, one)
        scores = [grade_all(g, [receipt])[0] for g in (workflow.grader, workflow.reward)]
        return all(
            _good(score) and not (score.invalid or score.hindered or score.missed)
            for score in scores
        )

    def _teach(
        self, method: Method, job: TrainingJob, lesson: Lesson, start: str, limit: float
    ) -> tuple[str, ModelManifest, float]:
        there = self._there
        # Named after everything that decides the result, so the same training is the same job.
        name = f"cycle-{digest_of([method, job.digest(), lesson.to_json()])[7:19]}"
        key = f"train/{name}"
        about: dict[str, Any] = {
            "scope_id": there.spec.scope_id,
            "provenance": LOOP,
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
        trainer = there.session("trainer")
        try:
            metrics, manifest_json = there.teach(
                key,
                lambda: there.platform.teach(key, name, there.work, method, job, lesson, start),
                self._permit,
            )
        except JobFailed as failed:
            # One method that breaks must not end the others' chance.
            trainer.append(Trial(**about, status=TrialStatus.FAILED))
            raise TrialFailed(f"{method} failed: {failed.message}", limit) from failed
        manifest = ModelManifest.model_validate_json(manifest_json)
        if manifest.digest() == job.base:
            # Not a new model, so there is no candidate to keep.
            trainer.append(Trial(**about, status=TrialStatus.FAILED))
            return start, manifest, float(metrics["seconds"])
        there.know(name, manifest)
        trainer.append(
            Trial(
                **about,
                record_id=f"trial-{name}",
                status=TrialStatus.COMPLETED,
                candidate_model=manifest.digest(),
            )
        )
        return name, manifest, float(metrics["seconds"])


def led_through(harness: Harness, spec: TaskSpec, simulator: Simulator, case: Case) -> Led:
    """How the customer's own agent shows the model that a step of it was stopped."""

    def led(
        steps: Sequence[ToolCall], result: ToolResult, then: Sequence[Action]
    ) -> list[Demonstration]:
        [*said, _] = replies_for(harness, steps, "")
        first = len(said)
        # One after the other, since each is learned after what the one before it showed.
        further = [a.model_copy(update={"at_once": False}) for a in then if isinstance(a, ToolCall)]
        # If it ends with a step, the agent goes on after that and needs something to end with.
        last = then[-1]
        said += replies_for(harness, further, "done" if isinstance(last, ToolCall) else _said(last))
        about = harness, spec, simulator, case, steps, "", said
        try:
            _, asked = lead(*about, instead=(len(steps), result), further=len(further))
        except ContractError as problem:
            if problem.code != "not_repeatable":
                raise
            return []
        if len(asked) < first + len(then):
            return []
        return as_asked(asked[first : first + len(then)], opening(case))

    return led


def _require_same_agent(workflow: Workflow, lived: Sequence[Lived]) -> None:
    """A model is trained for the agent that it will work for, so that one has to be known here."""
    named = [one for one in lived if one.harness]
    if not named:
        return
    newest = max(named, key=lambda one: one.task.decision_at)
    ours = None if workflow.harness is None else workflow.harness.version
    if newest.harness != {ours}:
        theirs = ", ".join(sorted(str(name or "one without a name") for name in newest.harness))
        raise ContractError("other_agent", f"live work is done by {theirs}, not {ours or 'Core'}")


_UNCORRECTED = "no expert has corrected it yet"


def _origins(worked: Iterable[Worked]) -> dict[str, str]:
    return {w.case.case_id: w.origin for w in worked if w.origin is not None}


def _items(worked: Iterable[Worked]) -> dict[str, tuple[tuple[str, str], ...]]:
    return {w.case.case_id: (*(("expertise", n) for n in w.taught_by), *w.shown) for w in worked}


def _made_by(producer: str) -> Provenance:
    return Provenance(source=LOOP.source, producer=producer)


def _good(score: CaseScore) -> bool:
    return score.success and not score.errors


def _agree(judged: Sequence[tuple[CaseScore, CaseScore]]) -> str | None:
    """Why the judge of the tests and the judge of the training cannot both be right. A training
    judge that lets more pass would teach a model to please it."""
    if judged and judged[0][0].findings:
        return _agree_on_criteria(judged)
    lenient = sum(_good(reward) and not _good(score) for score, reward in judged)
    differ = sum(_good(reward) != _good(score) for score, reward in judged)
    if lenient > MAXIMUM_LENIENCE * len(judged):
        return f"the training judge passed {lenient} of {len(judged)} attempts that fail the test"
    if differ > MAXIMUM_DISAGREEMENT * len(judged):
        return f"the two judges differ on {differ} of {len(judged)} attempts"
    return None


def _without_kinds(totals: Mapping[str, Any], kept: bool, uncertain: bool) -> str:
    """How a test went, for people who may not know how any kind of case in it did."""
    missed = [MISSED[one] for total in totals.values() for one in total.get("missed", ())]
    missed += [] if kept else [MISSED["kept"]]
    if missed:
        return "; ".join(dict.fromkeys(missed))
    return "a person has to say how some answers went" if uncertain else "passed every mark"


def _by_kind(risks: Mapping[str, Sequence[Risk]], limit: float) -> str:
    """Where serious errors were made, as a share of the cases in which they could be, and where
    there were too few cases to show that they stay within the limit."""
    told = [
        f"{name}, {risk.kind}: {risk.errors} of {risk.cases} ({risk.rate:.1%})"
        + (f" and {risk.unknown} that nobody can tell" if risk.unknown else "")
        for name, found in risks.items()
        for risk in found
        if risk.kind != EVERYTHING and (risk.errors or risk.unknown)
    ]
    few = [
        f"{name}, {risk.kind}: none in {risk.situations}, could be up to {risk.at_most:.1%}"
        for name, found in risks.items()
        for risk in found
        if risk.kind != EVERYTHING and not (risk.errors or risk.unknown) and risk.at_most > limit
    ]
    return (f". Serious errors by kind of case: {'; '.join(told)}" if told else "") + (
        f". Too few cases to show that serious errors stay within {limit:.1%}: {'; '.join(few)}"
        if few
        else ""
    )


def _agree_on_criteria(judged: Sequence[tuple[CaseScore, CaseScore]]) -> str | None:
    """One criterion can turn a whole answer, so whole answers would differ far more often."""
    pairs = [
        (mine.met, other.met)
        for score, reward in judged
        for mine, other in zip(score.findings, reward.findings, strict=True)
        # A program finds the same for both.
        if (mine.by, other.by) != (PROGRAM, PROGRAM)
    ]
    lenient = [
        (score, reward)
        for score, reward in judged
        if reward.success and (score.errors or (not score.success and score.doubt < 1))
    ]
    differ = sum(mine is not other for mine, other in pairs)
    if len(lenient) > MAXIMUM_CRITERIA_LENIENT * len(judged):
        return f"the training judge passed {len(lenient)} of {len(judged)} failing answers"
    if differ > MAXIMUM_CRITERIA_APART * len(pairs):
        return f"the two judges differ on {differ} of {len(pairs)} criteria"
    return None


def _lookup(groups: Mapping[str, str]) -> Callable[[CaseScore], str]:
    return lambda score: groups[score.case_id]


def _counted(reasons: Any) -> dict[str, int]:
    found: dict[str, int] = {}
    for reason in reasons:
        found[str(reason)] = found.get(str(reason), 0) + 1
    return found


def _most(found: Any) -> list[tuple[Cause, int]]:
    outside = [(c, n) for c, n in found.causes.items() if c is not Cause.MODEL_BEHAVIOUR]
    return sorted(outside, key=lambda item: -item[1])


def _said(action: Action) -> str:
    return action.text if isinstance(action, ToolCall) else action.message
