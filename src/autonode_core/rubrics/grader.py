"""Marks answers by the rubric that came with the task, and by what was done besides."""

import json
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor

from autonode_core.contracts.base import Contract, Identifier, digest_of
from autonode_core.contracts.rubric import Criterion, Finding, Rubric
from autonode_core.environments import Receipt
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.evaluation.grading import CaseScore, Grader
from autonode_core.models.agent import opening_messages
from autonode_core.rubrics.judges import Brief, Judge
from autonode_core.rubrics.scoring import PROGRAM, NothingChanged, ScoringRule, check, score
from autonode_core.workflows import TaskSpec


class JudgeCheck(Contract):
    """How one judge did against people's marks. See judge_check.check_judge."""

    judge: Identifier
    # Criteria that the expert and the judge both answered.
    marks: int
    agreement: float
    # Between the expert and a second one, on the same criteria.
    people_agreement: float | None
    # Failed musts and serious errors by the expert's word, and how many the judge let pass.
    failed: int
    wrong_passes: int
    unsure: int
    # Where a program and the expert differ, as answer and criterion. The rubric needs mending.
    program_differs: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()


class RubricGrader:
    """Programs rule out what they can, and the judge decides the rest."""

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
        if proof is not None and proof.judge != judge.name:
            raise ContractError("wrong_proof", f"{proof.judge} was checked, not {judge.name}")
        self.judge, self.rule, self.proof = judge, rule or ScoringRule(), proof
        self.actions = actions
        self._pool = ThreadPoolExecutor(parallel, thread_name_prefix="judge")
        about = [judge.name, self.rule.digest(), *([actions.version] if actions else [])]
        self.version = f"rubric.v2:{digest_of(about)[7:19]}"

    @property
    def problems(self) -> tuple[str, ...]:
        """Why its marks may not be used yet."""
        if self.proof is None:
            return (f"the judge {self.judge.name} was never checked against people's marks",)
        return self.proof.problems

    def findings(self, receipt: Receipt) -> tuple[Finding, ...]:
        rubric, answer = rubric_of(receipt), receipt.final_message or ""
        if not answer.strip():
            return tuple(
                Finding(criterion=c.name, met=False, reason="there is no answer", by=PROGRAM)
                for c in rubric.criteria
            )
        brief = Brief(task=shown(receipt), answer=answer)

        def decide(criterion: Criterion) -> Finding:
            if criterion.check is None or check(answer, criterion.check):
                return self.judge.decide(brief, criterion)
            return Finding(
                criterion=criterion.name, met=False, reason="it is not there", by=PROGRAM
            )

        return tuple(self._pool.map(decide, rubric.criteria))

    def grade(self, receipt: Receipt) -> CaseScore:
        return self.scored(receipt, self.findings(receipt))

    def scored(self, receipt: Receipt, findings: Iterable[Finding]) -> CaseScore:
        done = self.actions.grade(receipt) if self.actions else None
        return score(receipt, tuple(findings), self.rule, done)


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
    findings = [
        Finding(criterion=found.criterion, met=people[found.criterion], by="person")
        if found.criterion in people
        else found
        for found in grader.findings(receipt)
    ]
    return grader.scored(receipt, findings)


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


def require_trusted(grader: object, use: str) -> None:
    """Graders that need no proof have no problems."""
    problems: Iterable[str] = getattr(grader, "problems", ())
    if found := "; ".join(problems):
        raise PolicyViolation("judge_not_proven", f"cannot be used for {use}: {found}")
