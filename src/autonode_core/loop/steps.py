"""What one cycle does: gather, diagnose, try every method, test, and release.

It holds nothing that a restart may lose, and it decides nothing about the kind of work.
"""

import json
import random
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any
from uuid import uuid4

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
    DatasetVersion,
    Evaluation,
    Method,
    Provenance,
    Selection,
    Split,
    Trial,
    TrialStatus,
)
from autonode_core.contracts.base import digest_of
from autonode_core.environments import Case, Receipt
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
from autonode_core.evaluation.compare import EVERYTHING
from autonode_core.loop.deployment import Deployment
from autonode_core.loop.evidence import Lived
from autonode_core.loop.examples import record_examples
from autonode_core.loop.exams import Seen, group_mark, request_mark
from autonode_core.loop.platform import Asked, Questions, opening
from autonode_core.loop.retries import Retries
from autonode_core.loop.workflow import Worked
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
from autonode_core.training import JOBS, Demonstration, Lesson, TrainingJob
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

# One for each method and a sequence, all with the methods' own settings. A method with more
# versions than the others would have more chances to be lucky.
RECIPES: tuple[Recipe, ...] = (
    Recipe(name="supervised", stages=(Method.SFT,)),
    Recipe(name="teacher", stages=(Method.DISTILLATION,)),
    Recipe(name="corrections", stages=(Method.SELF_DISTILLATION,)),
    Recipe(name="practice", stages=(Method.REINFORCEMENT,)),
    Recipe(name="supervised_then_practice", stages=(Method.SFT, Method.REINFORCEMENT)),
)


@dataclass(frozen=True)
class Material:
    """What one cycle learns from. Every method gets the same requests."""

    dataset_id: str
    # In a fixed random order, so that a share of them is as varied as the whole.
    worked: tuple[Worked, ...]
    # The answers as training examples, by the message that opens the request.
    answers: dict[str, Demonstration]

    @property
    def origins(self) -> dict[str, str]:
        return {w.case.case_id: w.origin for w in self.worked if w.origin is not None}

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
        about = {
            "live": len(lived),
            "worked": sum(one.worked is not None for one in lived),
            "skipped": _counted(one.skipped for one in lived if one.worked is None),
        }
        found = [one.worked for one in lived if one.worked is not None]
        found += workflow.practice(self.plan.practice)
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
        self._write(f"{there.name}-gathered.json", json.dumps(about, indent=2))
        if not chosen:
            return Curated(dataset_id=NOTHING)
        there.remember(there.learned().and_also(workflow, [worked.case for worked in chosen]))
        return Curated(dataset_id=self._gather(chosen))

    def _gather(self, chosen: Sequence[Worked]) -> str:
        origins = {w.case.case_id: w.origin for w in chosen if w.origin is not None}
        attempts = [(worked.case, worked.answer) for worked in chosen]
        dataset_id, answers = self._examples(attempts, _made_by("expert"), origins)
        stored = {
            "worked": [worked.to_json() for worked in chosen],
            "answers": [vars(demo) for demo in answers],
        }
        self._write(f"{dataset_id}.json", json.dumps(stored))
        return dataset_id

    def _free(self, worked: Worked, kept: Seen) -> bool:
        """Whether nothing of it is used for measuring, now or later."""
        workflow = self._workflow
        group = workflow.group_of(worked.case)
        return (
            request_mark(workflow, worked.case) not in kept.requests
            and group_mark(workflow, worked.case) not in kept.groups
            and not self.deployment.is_reserved(group)
        )

    def _examples(
        self,
        attempts: Sequence[tuple[Case, Receipt]],
        made_by: Provenance,
        origins: Mapping[str, str],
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
        )
        return made.dataset.record_id, made.demonstrations

    def material(self, dataset_id: str) -> Material | None:
        """Without what was withdrawn since it was gathered. None if nothing is left."""
        found = json.loads((self.deployment.folder / f"{dataset_id}.json").read_text())
        worked = tuple(Worked.from_json(one) for one in found["worked"])
        lost = {one.origin for one in worked if one.origin} & self.deployment.withdrawn()
        if lost:
            worked = tuple(one for one in worked if one.origin not in lost)
            if not worked:
                return None
            # The same rest leads to the same dataset, so a restart finds its jobs again.
            path = self.deployment.folder / f"rest-{digest_of([dataset_id, *sorted(lost)])[7:19]}"
            if not path.exists():
                self._write(path.name, self._gather(worked))
            return self.material(path.read_text())
        answers = [Demonstration(**demo) for demo in found["answers"]]
        return Material(dataset_id, worked, {_opening(demo): demo for demo in answers})

    def verified(
        self, material: Material, cases: Sequence[Case], receipts: Sequence[Receipt], producer: str
    ) -> tuple[str, list[Demonstration]]:
        """Only the attempts that turn out right when they are taken again. Kept, so that a restart
        leads to the same dataset and so to the same training job."""
        name = digest_of([material.dataset_id, producer, *(r.model_dump_json() for r in receipts)])
        path = self.deployment.folder / f"examples-{name[7:19]}.json"
        if not path.exists():
            by_case = {case.case_id: case for case in cases}
            attempts = [(by_case[receipt.case_id], receipt) for receipt in receipts]
            made = self._examples(attempts, _made_by(producer), material.origins)
            self._write(path.name, json.dumps([made[0], [vars(demo) for demo in made[1]]]))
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
                fields=shown, proven_gain=proven or 0.0, available=proven is not None
            )
        helped = gain(self.with_notes(there.base_name, worked, retry=False))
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
            environment=self._environment(judged),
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
        first = Decoding(max_tokens=self._workflow.reply_tokens)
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

    # Choosing

    def select(self, key: str, data: Curated, maximum_compute: float, permit: Permit) -> Selected:
        self._permit = permit
        if data.dataset_id == NOTHING:
            return Selected(candidate=None, compute=0, reason="there is nothing to learn from yet")
        there, material = self.deployment, self.material(data.dataset_id)
        if material is None:
            why = "permission for everything that was gathered has been withdrawn"
            return Selected(candidate=None, compute=0, reason=why)
        self._permit = permit = _While(permit, there, material.origins.values())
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
            return Tested(accepted=False, evaluation_id=NOT_TESTED, reason=WITHDRAWN)
        kept = self._kept(new_name)
        retention = {"earlier_releases": all(kept.values())}
        judged: list[tuple[CaseScore, CaseScore]] = []
        chosen = there.usable(holdout)
        for name, asked in chosen.items():
            old, *_ = there.measured(parent, {name: asked}, permit)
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

        def wait() -> None:
            there.wait()
            there.tell(rollouts[-1], since)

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
            dataset_id, lesson, seconds = self._lesson(stage, model, effort, spent)
            # Making the examples is part of what the method costs.
            spent += seconds
            if spent >= compute:
                raise TrialFailed(f"preparing for {stage} took all the compute", spent)
            settings: dict[str, Any] = dict(recipe.settings) if number == len(recipe.stages) else {}
            if stage is Method.REINFORCEMENT:
                steps = max(1, round(effort * there.plan.reinforcement_steps))
                settings = {"steps": steps, **settings}
            settings = {**self._room(stage), **there.plan.settings.get(stage, {}), **settings}
            job = JOBS[stage](
                base=manifest.digest(),
                dataset_id=dataset_id,
                seed=seed,
                # Loading and saving count too, and need their share of the time.
                max_minutes=TRAINING_SHARE * (compute - spent) / 60,
                **{**({} if stage is Method.REINFORCEMENT else {"epochs": 1}), **settings},
            )
            model, manifest, seconds = self._teach(stage, job, lesson, model, compute - spent)
            spent += seconds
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
        if usual:
            return {}
        if method is Method.REINFORCEMENT:
            return {
                "max_tokens": workflow.prompt_tokens,
                "max_reply_tokens": workflow.reply_tokens,
                "max_attempt_tokens": max(3000, workflow.reply_tokens),
                "batch_size": 1,
            }
        return {"max_tokens": workflow.context, "batch_size": 1}

    def _lesson(
        self, method: Method, model: str, effort: float, spent: float
    ) -> tuple[str, Lesson, float]:
        """The dataset, what this method takes from it, and the seconds that took."""
        steps, material = self._steps, self._material
        worked = material.share(effort)
        cases = [one.case for one in worked]
        if method is Method.REINFORCEMENT:
            return material.dataset_id, Lesson(cases=cases), 0
        if method is Method.SFT:
            openings = [opening(case) for case in cases]
            answers = [material.answers[o] for o in openings if o in material.answers]
            return material.dataset_id, Lesson(answers), 0
        by_teacher = method is Method.DISTILLATION
        asked = steps.to_teacher(cases) if by_teacher else steps.with_notes(model, worked)
        try:
            receipts, seconds = self._there.ask(asked, self._permit)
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


_UNCORRECTED = "no expert has corrected it yet"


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


def _opening(demo: Demonstration) -> str:
    return str(demo.messages[1]["content"])
