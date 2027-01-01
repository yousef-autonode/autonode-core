"""What a customer's systems hand over besides the captured work itself.

A connector calls these on a schedule. All of them are safe to repeat.
"""

from collections.abc import Iterable, Sequence
from typing import cast

from autonode_core.capture import Coverage, SourceOutcome, reconcile_outcomes
from autonode_core.contracts import CorrectedStep, Correction, PrivateEvidence, Provenance, Task
from autonode_core.contracts.records import Fields
from autonode_core.contracts.rubric import Rubric
from autonode_core.environments.simulator import State
from autonode_core.errors import ContractError
from autonode_core.loop.deployment import Deployment
from autonode_core.loop.evidence import AFTER, BEFORE


class Intake:
    def __init__(self, deployment: Deployment, systems: Provenance, experts: Provenance) -> None:
        """Whose word each kind of record is. The observation policy says which sources count."""
        self._there, self._systems, self._experts = deployment, systems, experts

    def states(self, source_ref: str, before: State, after: State) -> None:
        """What the systems held just before and just after the request, in the simulator's form.

        Models never see it. Without it a request can be counted, but not learned from.
        """
        task, session = self._task(source_ref), self._there.session("evaluator")
        values = cast(Fields, {BEFORE: before, AFTER: after})
        earlier = session.all(PrivateEvidence, task.record_id)
        if earlier and earlier[-1].values == values:
            return
        session.append(
            PrivateEvidence(
                scope_id=task.scope_id,
                provenance=self._systems,
                task_id=task.record_id,
                values=values,
                revision=len(earlier) + 1,
                supersedes=earlier[-1].record_id if earlier else None,
            )
        )

    def outcomes(
        self, found: Iterable[SourceOutcome], started_refs: Sequence[str] | None = None
    ) -> Coverage:
        """How requests ended, as the source system says. Serious errors go in details, as errors,
        under the names in the acceptance policy."""
        there = self._there
        reader, family = there.session("reader"), there.spec.task_family
        return reconcile_outcomes(reader, family, found, self._systems, there.now(), started_refs)

    def correction(
        self,
        source_ref: str,
        author: str,
        steps: Sequence[CorrectedStep] = (),
        message: str = "",
        note: str = "",
        cause: str | None = None,
        no_change: bool = False,
        rubric: Rubric | None = None,
        alternatives: Sequence[Sequence[CorrectedStep]] = (),
    ) -> None:
        """How an expert says a request should have been handled. Their last word counts.

        Words alone do not say what the systems should hold in the end. If the right answer changes
        nothing there, say so with no_change. Otherwise give the steps. Work that is judged by what
        it says needs a rubric instead. alternatives holds other ways that are just as right.
        """
        task, reader = self._task(source_ref), self._there.session("reader")
        curator = self._there.session("curator")
        earlier = [c for c in curator.all(Correction, task.record_id) if c.author == author]
        given = Correction(
            scope_id=task.scope_id,
            provenance=self._experts,
            task_id=task.record_id,
            author=author,
            steps=tuple(steps),
            message=message,
            note=note,
            cause=cause,
            no_change=no_change,
            rubric=rubric,
            alternatives=tuple(tuple(way) for way in alternatives),
            revision=len(earlier) + 1,
            supersedes=earlier[-1].record_id if earlier else None,
        )
        if (
            not earlier
            or earlier[-1].policy_fields() != given.policy_fields()
            or (earlier[-1].cause, earlier[-1].no_change) != (cause, no_change)
        ):
            reader.append(given)

    def _task(self, source_ref: str) -> Task:
        family = self._there.spec.task_family
        for task in self._there.session("reader").all(Task):
            if task.source_ref == source_ref and task.task_family == family:
                return task
        raise ContractError("unknown_task", f"no request {source_ref} was captured")
