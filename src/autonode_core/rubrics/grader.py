"""Marks answers by the rubric that came with the task."""

import json
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor

from autonode_core.contracts.base import Contract, Identifier, digest_of
from autonode_core.contracts.rubric import Criterion, Finding, Rubric
from autonode_core.environments import Receipt
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.evaluation.grading import CaseScore
from autonode_core.models.agent import opening_messages
from autonode_core.rubrics.judges import Brief, Judge
from autonode_core.rubrics.scoring import PROGRAM, ScoringRule, check, score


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
    """Programs check what they can, and the judge the rest."""

    def __init__(
        self,
        judge: Judge,
        rule: ScoringRule | None = None,
        proof: JudgeCheck | None = None,
        parallel: int = 16,
    ) -> None:
        """Without a proof that the judge agrees with people, nothing may be trained or released
        with it. It can be measured."""
        if proof is not None and proof.judge != judge.name:
            raise ContractError("wrong_proof", f"{proof.judge} was checked, not {judge.name}")
        self.judge, self.rule, self.proof = judge, rule or ScoringRule(), proof
        self._pool = ThreadPoolExecutor(parallel, thread_name_prefix="judge")
        self.version = f"rubric.v1:{digest_of([judge.name, self.rule.digest()])[7:19]}"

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
            if criterion.check is None:
                return self.judge.decide(brief, criterion)
            met = check(answer, criterion.check)
            return Finding(criterion=criterion.name, met=met, by=PROGRAM)

        return tuple(self._pool.map(decide, rubric.criteria))

    def grade(self, receipt: Receipt) -> CaseScore:
        return score(receipt, self.findings(receipt), self.rule)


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
    return score(receipt, findings, grader.rule)


def require_trusted(grader: object, use: str) -> None:
    """Graders that need no proof have no problems."""
    problems: Iterable[str] = getattr(grader, "problems", ())
    if found := "; ".join(problems):
        raise PolicyViolation("judge_not_proven", f"cannot be used for {use}: {found}")
