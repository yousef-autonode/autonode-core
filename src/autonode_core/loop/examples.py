"""Makes training examples by sending worked cases through the whole data path."""

from collections import Counter
from collections.abc import Collection, Hashable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from autonode_core.capture import Recorder
from autonode_core.contracts import DatasetVersion, Outcome, Provenance, Split, Task
from autonode_core.data import Behind, RowStore, SplitPlan, build_datasets
from autonode_core.environments import AttemptResult, Case, Receipt, Simulator, reproduce
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, Grader, grade_all
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger
from autonode_core.training import Demonstration, demonstration
from autonode_core.workflows import TaskSpec

# Appended to the family of tasks that were repeated for practice, so nobody takes them for work.
PRACTICE = "_practice"


@dataclass(frozen=True)
class Examples:
    dataset: DatasetVersion
    demonstrations: list[Demonstration]
    # Why attempts were not used as examples.
    rejected: Counter[str]


def record_examples(
    ledger: Ledger,
    policy: AccessPolicy,
    rows: Path,
    work: tuple[TaskSpec, Simulator, Grader],
    duplicate_on: tuple[str, ...],
    attempts: Iterable[tuple[Case, Receipt]],
    provenance: Provenance,
    tag: str = "",
    origins: Mapping[str, str] | None = None,
    behind: Behind | None = None,
) -> Examples:
    """Take every attempt again, and keep the right ones.

    A wrong or altered attempt is caught here, whoever made it. tag tells apart several rounds in
    one ledger. origins names, by case, the live task it was first seen as, and
    behind everything else it owes something to.
    """
    roles = {
        identity.role.value: ledger.session(policy, identity) for identity in policy.identities
    }
    reader, curator, trainer = roles["reader"], roles["curator"], roles["trainer"]
    spec, simulator, grader = work
    now = datetime.now(UTC)
    links: dict[str, set[Hashable]] = {}
    repeats: dict[str, str] = {}
    owed: dict[str, Collection[tuple[str, str]]] = {}
    rejected: Counter[str] = Counter()
    for case, receipt in attempts:
        task = Task(
            scope_id=spec.scope_id,
            provenance=provenance,
            task_family=spec.task_family + PRACTICE,
            spec_version=spec.version,
            source_ref=case.case_id + tag,
            inputs=case.inputs,
            decision_at=now,
            outcome_due_at=now + timedelta(seconds=spec.outcome_due_seconds),
        )
        reader.append(task)
        recorder = Recorder(reader, task.record_id, f"{task.record_id}/1", provenance)
        result = reproduce(spec, simulator, case, receipt, recorder)
        recorder.end(result.status)
        if not recorder.flush() or recorder.stats.refused:
            raise ContractError("capture_failed", f"{case.case_id}: {recorder.stats}")
        (score,) = grade_all(grader, [result.receipt])
        outcome = Outcome(
            scope_id=spec.scope_id,
            provenance=provenance,
            task_id=task.record_id,
            success=score.success and not score.errors,
            observed_at=datetime.now(UTC),
        )
        reader.append(outcome)
        reason = unusable(result, score)
        if reason:
            rejected[reason] += 1
        else:
            links[task.record_id] = {case.family}
            if origins and case.case_id in origins:
                repeats[task.record_id] = origins[case.case_id]
            if behind and case.case_id in behind:
                owed[task.record_id] = behind[case.case_id]
    if not links:
        raise ContractError("no_demonstrations", f"every attempt was rejected: {dict(rejected)}")

    store = RowStore(rows)
    plan = SplitPlan(salt="practice-1", shares={Split.TRAIN: 1.0})
    about = list(links), links, duplicate_on, plan, provenance
    built = build_datasets(curator, store, *about, origins=repeats, behind=owed)
    rejected += built.exclusion_counts
    dataset = built.datasets[Split.TRAIN]
    loaded = store.load(trainer, dataset.record_id)
    return Examples(dataset, [demonstration(spec, row) for row in loaded], rejected)


def unusable(result: AttemptResult, score: CaseScore) -> str | None:
    if score.errors:
        return "serious_error"
    if not score.success:
        return "wrong_result"
    if score.invalid:
        return "invalid_call"
    if not (result.receipt.final_message or "").strip():
        return "no_final_reply"
    return None
