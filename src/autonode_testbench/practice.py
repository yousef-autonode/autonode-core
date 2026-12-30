"""Makes demonstrations by sending attempts through the whole data path."""

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from autonode_core.capture import Recorder
from autonode_core.contracts import DatasetVersion, Outcome, Provenance, Split, Task
from autonode_core.data import RowStore, SplitPlan, build_datasets, near_key
from autonode_core.environments import AttemptResult, Case, Receipt, reproduce, run_attempt
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, grade_all
from autonode_core.models.agent import opening_messages
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger
from autonode_core.training import Demonstration, demonstration
from autonode_testbench.family import Family
from autonode_testbench.helpdesk import (
    HELPDESK,
    generate_cases,
)
from autonode_testbench.measure import reserved_requests
from autonode_testbench.wording import PRACTICE

# Never used for measuring anything.
PRACTICE_SEED = 1
PROVENANCE = Provenance(source="simulator", producer="expert")


def practice_cases(count: int) -> list[Case]:
    reserved = reserved_requests()
    cases = generate_cases(PRACTICE_SEED, count, PRACTICE)
    return [case for case in cases if near_key(case.inputs["message"]) not in reserved]


def notes_for(cases: Iterable[Case], family: Family = HELPDESK) -> dict[str, str]:
    """The reviewer's note for each case, keyed by the opening message the model is shown."""
    return {
        opening_messages({"instructions": ""}, case.inputs)[1]["content"]: family.correction(case)
        for case in cases
    }


@dataclass(frozen=True)
class Practice:
    dataset: DatasetVersion
    demonstrations: list[Demonstration]
    # Why attempts were not used as examples.
    rejected: Counter[str]


def make_demonstrations(
    ledger: Ledger,
    policy: AccessPolicy,
    rows: Path,
    count: int,
    attempts: Mapping[str, Receipt] | None = None,
    provenance: Provenance = PROVENANCE,
    family: Family = HELPDESK,
    cases: Sequence[Case] | None = None,
    tag: str = "",
    origins: Mapping[str, str] | None = None,
) -> Practice:
    """The scripted expert's attempts, or those given by case. Only correct ones become examples.

    Without cases, that many helpdesk requests are made up. Given attempts are taken again here, so
    a wrong or altered one is caught whoever made it. tag tells apart several rounds in one ledger.
    origins names, by case, the live task it was first seen as.
    """
    roles = {
        identity.role.value: ledger.session(policy, identity) for identity in policy.identities
    }
    reader, curator, trainer = roles["reader"], roles["curator"], roles["trainer"]
    spec, simulator, grader = family.spec(), family.simulator(), family.grader()
    now = datetime.now(UTC)
    links: dict[str, set[Hashable]] = {}
    repeats: dict[str, str] = {}
    rejected: Counter[str] = Counter()
    for case in practice_cases(count) if cases is None else cases:
        if attempts is not None and case.case_id not in attempts:
            rejected["not_attempted"] += 1
            continue
        task = Task(
            scope_id=spec.scope_id,
            provenance=provenance,
            task_family=spec.task_family,
            spec_version=spec.version,
            source_ref=case.case_id + tag,
            inputs=case.inputs,
            decision_at=now,
            outcome_due_at=now + timedelta(seconds=spec.outcome_due_seconds),
        )
        reader.append(task)
        recorder = Recorder(reader, task.record_id, f"{task.record_id}/1", provenance)
        if attempts is None:
            result = run_attempt(spec, simulator, case, family.expert(case), listener=recorder)
        else:
            result = reproduce(spec, simulator, case, attempts[case.case_id], recorder)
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
        reason = _unusable(result, score)
        if reason:
            rejected[reason] += 1
        else:
            links[task.record_id] = {case.family}
            if origins and case.case_id in origins:
                repeats[task.record_id] = origins[case.case_id]
    if not links:
        raise ContractError("no_demonstrations", f"every attempt was rejected: {dict(rejected)}")

    store = RowStore(rows)
    plan = SplitPlan(salt="helpdesk-practice-1", shares={Split.TRAIN: 1.0})
    built = build_datasets(
        curator,
        store,
        list(links),
        links,
        family.duplicate_on,
        plan,
        provenance,
        origins=repeats,
    )
    rejected += built.exclusion_counts
    dataset = built.datasets[Split.TRAIN]
    loaded = store.load(trainer, dataset.record_id)
    return Practice(dataset, [demonstration(spec, row) for row in loaded], rejected)


def _unusable(result: AttemptResult, score: CaseScore) -> str | None:
    if score.errors:
        return "serious_error"
    if not score.success:
        return "wrong_result"
    if score.invalid:
        return "invalid_call"
    if not (result.receipt.final_message or "").strip():
        return "no_final_reply"
    return None
