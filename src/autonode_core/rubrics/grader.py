"""Marks answers by the rubric that came with the task, and by what was done besides."""

import json
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor

from autonode_core.contracts.base import Contract, Identifier, digest_of
from autonode_core.contracts.rubric import Criterion, FieldCheck, Finding, Kind, Rubric
from autonode_core.environments import Receipt
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.evaluation.grading import CaseScore, Grader, grade
from autonode_core.models.agent import opening_messages
from autonode_core.rubrics.fields import contradiction
from autonode_core.rubrics.judges import Brief, Judge
from autonode_core.rubrics.scoring import PROGRAM, NothingChanged, ScoringRule, check, score
from autonode_core.workflows import TaskSpec


class JudgeCheck(Contract):
    """How one judge did against people's marks. See judge_check.check_judge."""

    judge: Identifier
    # The kind of work it was checked on. It says nothing about any other.
    work: Identifier
    # How answers were marked, besides the judge: the rule, and the check of what was done.
    version: Identifier
    # Criteria that the expert and the judge both answered.
    marks: int
    agreement: float
    # Between the expert and a second one, on the same criteria.
    people_agreement: float | None
    # Failed musts and serious errors by the expert's word, and how many the judge let pass.
    failed: int
    wrong_passes: int
    unsure: int
    # Whole answers for which the expert said whether they would use them, and how many they would
    # not use. Then how often a pass means that they would: by the rubric as the expert filled it
    # in, which shows whether the rubric asks the right things, and by this grader.
    answers: int
    unusable: int
    rubric_agreement: float
    grader_agreement: float
    # Answers they would not use that pass all the same.
    unusable_passes: int
    # Right answers with a figure in the text that contradicts the right field, and how many of
    # them passed for right. Only for work that gives figures in fields.
    planted: int = 0
    planted_missed: int = 0
    # The answers on which the filled-in rubric and the expert differ. These rubrics need mending.
    rubric_differs: tuple[str, ...] = ()
    # Where a program and the expert differ, as answer and criterion. The rubric needs mending.
    program_differs: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()


class RubricGrader:
    """Programs rule out what they can, and the judge decides the rest."""

    # Only the check of the actions depends on them, so the judge is asked once.
    knows_several_ends = True

    def __init__(
        self,
        judge: Judge,
        rule: ScoringRule | None = None,
        proof: JudgeCheck | None = None,
        parallel: int = 16,
        actions: Grader | None = None,
    ) -> None:
        """Without a proof that the judge agrees with people, nothing may be trained or released
        with it. It can be measured.

        actions looks at what the attempt did to the systems. Work that has tools needs it, because
        an answer can claim anything."""
        self.judge, self.rule, self.proof = judge, rule or ScoringRule(), proof
        self.actions = actions
        self._pool = ThreadPoolExecutor(parallel, thread_name_prefix="judge")
        about = [judge.name, self.rule.digest(), *([actions.version] if actions else [])]
        self.version = f"rubric.v4:{digest_of(about)[7:19]}"
        if proof is not None and proof.judge != judge.name:
            raise ContractError("wrong_proof", f"{proof.judge} was checked, not {judge.name}")
        if proof is not None and proof.version != self.version:
            raise ContractError("wrong_proof", f"{judge.name} was checked with other rules")

    def problems(self, spec: TaskSpec) -> tuple[str, ...]:
        """Why its marks may not be used for this work yet."""
        if self.proof is None:
            return (f"the judge {self.judge.name} was never checked against people's marks",)
        if self.proof.work != work_of(spec):
            return (f"the judge was checked on {self.proof.work}, not on {work_of(spec)}",)
        return self.proof.problems

    def findings(self, receipt: Receipt) -> tuple[Finding, ...]:
        rubric, answer = rubric_of(receipt), receipt.final_message or ""
        if not answer.strip():
            return tuple(
                Finding(criterion=c.name, met=False, reason="there is no answer", by=PROGRAM)
                for c in rubric.criteria
            )
        brief = Brief(task=shown(receipt), answer=answer)

        return tuple(self._pool.map(lambda one: self.decide(brief, one), rubric.criteria))

    def again(self, receipt: Receipt) -> CaseScore:
        """Marks the same answer once more, without what the judge remembers of it."""
        afresh = getattr(self.judge, "afresh", self.judge)
        other = RubricGrader(afresh, self.rule, actions=self.actions)
        try:
            return other.grade(receipt)
        finally:
            other._pool.shutdown()

    def decide(self, brief: Brief, criterion: Criterion) -> Finding:
        how = criterion.check
        if how is not None and not check(brief.answer, how):
            return Finding(
                criterion=criterion.name, met=False, reason="it is not there", by=PROGRAM
            )
        found = self.judge.decide(brief, criterion)
        if not (isinstance(how, FieldCheck) and criterion.wanted and found.met):
            return found
        # A question of its own, because a right field is easily taken for a right answer.
        asked = Criterion(
            name="contradiction", kind=Kind.PENALTY, points=-1, text=contradiction(how.field)
        )
        other = self.judge.decide(brief, asked)
        if other.met is False:
            return found
        met = None if other.met is None else False
        reason = f"another value in the text: {other.reason}"[:1000]
        return found.model_copy(update={"met": met, "reason": reason})

    def grade(self, receipt: Receipt) -> CaseScore:
        return self.scored(receipt, self.findings(receipt))

    def scored(self, receipt: Receipt, findings: Iterable[Finding]) -> CaseScore:
        done = grade(self.actions, receipt) if self.actions else None
        return score(receipt, tuple(findings), self.rule, done)


def work_of(spec: TaskSpec) -> str:
    return f"{spec.scope_id}/{spec.task_family}"


def rubric_of(receipt: Receipt) -> Rubric:
    if receipt.rubric is None:
        raise ContractError("no_rubric", f"{receipt.case_id} has nothing to be marked by")
    return receipt.rubric


def shown(receipt: Receipt) -> str:
    """The task as the model saw it, and what its tools told it."""
    opened = opening_messages({"instructions": ""}, receipt.inputs or {})[1]["content"]
    looked = [
        f"{step.action.tool} {json.dumps(step.action.arguments, ensure_ascii=False)}\n"
        f"{step.result.status}: {json.dumps(step.result.result, ensure_ascii=False)}"
        for step in receipt.steps
    ]
    return "\n\n".join([str(opened), *looked])


def settle(grader: RubricGrader, receipt: Receipt, people: Mapping[str, bool]) -> CaseScore:
    """The score with a person's word on some criteria, by name."""
    unknown = people.keys() - {criterion.name for criterion in rubric_of(receipt).criteria}
    if unknown:
        raise ContractError("unmatched_criteria", ", ".join(sorted(unknown)))
    return grader.scored(receipt, with_people(grader.findings(receipt), people))


def with_people(findings: Iterable[Finding], people: Mapping[str, bool]) -> list[Finding]:
    return [
        Finding(criterion=found.criterion, met=people[found.criterion], by="person")
        if found.criterion in people
        else found
        for found in findings
    ]


def require_action_check(spec: TaskSpec, grader: object) -> None:
    if spec.tools and isinstance(grader, RubricGrader) and grader.actions is None:
        raise ContractError(
            "unchecked_actions",
            f"{spec.task_family} has tools, so its rubric grader needs a check of what was done",
        )


def require_separate_checks(one: RubricGrader, other: RubricGrader) -> None:
    """A mistake in one check must not be in both. Nothing changed is too simple to get wrong."""
    first, second = one.actions, other.actions
    if first is None or second is None or isinstance(first, NothingChanged):
        return
    if first.version == second.version:
        raise ContractError("one_judge", "training and testing need separate checks of actions")


def trust_problems(grader: object, spec: TaskSpec) -> tuple[str, ...]:
    """Graders without a judge need no proof."""
    return grader.problems(spec) if isinstance(grader, RubricGrader) else ()


def require_trusted(grader: object, spec: TaskSpec, use: str) -> None:
    if found := "; ".join(trust_problems(grader, spec)):
        raise PolicyViolation("judge_not_proven", f"cannot be used for {use}: {found}")
