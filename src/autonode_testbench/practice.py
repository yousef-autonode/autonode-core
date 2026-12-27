"""Makes helpdesk demonstrations by sending scripted attempts through the whole data path."""

from collections.abc import Hashable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from autonode_core.capture import Recorder
from autonode_core.contracts import DatasetVersion, Outcome, Provenance, Split, Task
from autonode_core.data import RowStore, SplitPlan, build_datasets, near_key
from autonode_core.environments import run_attempt
from autonode_core.errors import ContractError
from autonode_core.evaluation import grade_all
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger
from autonode_core.training import Demonstration, demonstration
from autonode_testbench.helpdesk import (
    SCOPE,
    FinalStateGrader,
    HelpdeskSimulator,
    expert,
    generate_cases,
    task_spec,
)
from autonode_testbench.measure import reserved_requests
from autonode_testbench.wording import PRACTICE

# Never used for measuring anything.
PRACTICE_SEED = 1
PROVENANCE = Provenance(source="simulator", producer="expert")


def make_demonstrations(
    ledger: Ledger, policy: AccessPolicy, rows: Path, count: int
) -> tuple[DatasetVersion, list[Demonstration]]:
    roles = {
        identity.role.value: ledger.session(policy, identity) for identity in policy.identities
    }
    reader, curator, trainer = roles["reader"], roles["curator"], roles["trainer"]
    spec, simulator, grader = task_spec(), HelpdeskSimulator(), FinalStateGrader()
    now = datetime.now(UTC)
    links: dict[str, set[Hashable]] = {}
    reserved = reserved_requests()
    for case in generate_cases(PRACTICE_SEED, count, PRACTICE):
        if near_key(case.inputs["message"]) in reserved:
            continue
        task = Task(
            scope_id=SCOPE,
            provenance=PROVENANCE,
            task_family=spec.task_family,
            spec_version=spec.version,
            source_ref=case.case_id,
            inputs=case.inputs,
            decision_at=now,
            outcome_due_at=now + timedelta(seconds=spec.outcome_due_seconds),
        )
        reader.append(task)
        recorder = Recorder(reader, task.record_id, f"{task.record_id}/1", PROVENANCE)
        result = run_attempt(spec, simulator, case, expert(case), listener=recorder)
        recorder.end(result.status)
        if not recorder.flush() or recorder.stats.refused:
            raise ContractError("capture_failed", f"{case.case_id}: {recorder.stats}")
        (score,) = grade_all(grader, [result.receipt])
        outcome = Outcome(
            scope_id=SCOPE,
            provenance=PROVENANCE,
            task_id=task.record_id,
            success=score.success and not score.errors,
            observed_at=datetime.now(UTC),
        )
        reader.append(outcome)
        links[task.record_id] = {case.family}

    store = RowStore(rows)
    plan = SplitPlan(salt="helpdesk-practice-1", shares={Split.TRAIN: 1.0})
    built = build_datasets(curator, store, list(links), links, ["message"], plan, PROVENANCE)
    dataset = built.datasets[Split.TRAIN]
    chosen = [r for r in store.load(trainer, dataset.record_id) if r.fields["success"] is True]
    return dataset, [demonstration(spec, row) for row in chosen]
