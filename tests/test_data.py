from collections.abc import Hashable
from pathlib import Path

import pytest
from bench import capture, store_outcome, store_task, succeeded
from conftest import PROVENANCE

from autonode_core.contracts import (
    DatasetVersion,
    Evaluation,
    Event,
    Method,
    Outcome,
    Release,
    ReleaseDecision,
    ReleaseMode,
    Revocation,
    Split,
    Task,
    Trial,
    TrialStatus,
)
from autonode_core.data import (
    Built,
    RowStore,
    SplitPlan,
    affected_by,
    build_datasets,
    group_families,
)
from autonode_core.environments import Case
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger, Session
from autonode_testbench.helpdesk import SCOPE, careful_agent, generate_cases

SHARES = {Split.TRAIN: 0.5, Split.VALIDATION: 0.2, Split.RELEASE: 0.2, Split.RETENTION: 0.1}
PLAN = SplitPlan(salt="v1", shares=SHARES)


@pytest.fixture
def store(tmp_path: Path) -> RowStore:
    return RowStore(tmp_path / "rows")


def record(reader: Session, cases: list[Case]) -> dict[str, set[Hashable]]:
    links: dict[str, set[Hashable]] = {}
    for case in cases:
        task, result, _ = capture(reader, case, careful_agent)
        store_outcome(reader, task, succeeded(result))
        links[task.record_id] = {case.family}
    return links


def distinct_cases(count: int) -> list[Case]:
    """The generator can ask the same thing twice; keep the first of each."""
    found = {str(c.inputs["message"]): c for c in reversed(generate_cases(1, count * 2))}
    return list(reversed(found.values()))[:count]


def build(
    curator: Session, store: RowStore, links: dict[str, set[Hashable]], plan: SplitPlan = PLAN
) -> Built:
    return build_datasets(curator, store, list(links), links, ["message"], plan, PROVENANCE)


def revoke(reader: Session, task_id: str) -> None:
    reader.append(
        Revocation(scope_id=SCOPE, provenance=PROVENANCE, task_id=task_id, reason="request")
    )


def test_every_row_traces_back_to_permitted_evidence(
    reader: Session, curator: Session, store: RowStore, policy: AccessPolicy
) -> None:
    built = build(curator, store, record(reader, generate_cases(1, 60)))
    rows = [r for d in built.datasets.values() for r in store.load(curator, d.record_id)]
    assert set(built.exclusion_counts) <= {"duplicate"}
    assert len(rows) + len(built.excluded) == 60
    for row in rows:
        outcome = curator.get(row.outcome_id)
        assert isinstance(outcome, Outcome) and outcome.task_id == row.task_id
        for event_id in row.event_ids:
            event = curator.get(event_id)
            assert isinstance(event, Event) and event.task_id == row.task_id
        # attempt_end fields may be stored but are not granted for training.
        assert "event_count" not in str(row.fields)


def test_related_cases_never_cross_splits(
    reader: Session, curator: Session, store: RowStore
) -> None:
    built = build(curator, store, record(reader, generate_cases(1, 200)))
    seen: dict[str, Split] = {}
    for split, dataset in built.datasets.items():
        assert dataset.row_count > 0
        for row in store.load(curator, dataset.record_id):
            assert seen.setdefault(row.family, split) is split
            child = row.derive("teacher", {"answer": "x"})
            assert PLAN.split_of(child.family) is split and child.derived_from == row.row_id


def test_links_join_families_through_other_tasks() -> None:
    families = group_families(
        {"a": {"p1"}, "b": {"p1", "s9"}, "c": {"s9"}, "d": {"p2"}, "e": set()}
    )
    assert families["a"] == families["b"] == families["c"] == "p1"
    assert len({families[t] for t in "ade"}) == 3


def test_a_duplicate_request_is_kept_once_and_ties_families_together(
    reader: Session, curator: Session, store: RowStore
) -> None:
    case = generate_cases(1, 1)[0]
    copy = case.model_copy(
        update={
            "family": "someone-else",
            "case_id": "R-copy",
            "inputs": {
                "request_id": case.case_id,
                "message": "  " + str(case.inputs["message"]).upper(),
            },
        }
    )
    # Asked by the same person as the copy, so it belongs with the original too.
    related = generate_cases(2, 1)[0].model_copy(update={"family": "someone-else"})
    links = record(reader, [case, copy, related])
    built = build(curator, store, links)
    rows = [r for d in built.datasets.values() for r in store.load(curator, d.record_id)]
    assert len(rows) == 2 and len({r.family for r in rows}) == 1
    assert list(built.exclusion_counts.items()) == [("duplicate", 1)]


def test_incomplete_and_revoked_tasks_are_excluded(
    reader: Session, curator: Session, store: RowStore
) -> None:
    links = record(reader, distinct_cases(20))
    revoked = next(iter(links))
    revoke(reader, revoked)
    unfinished = store_task(reader, generate_cases(2, 1)[0]).record_id
    built = build(curator, store, {**links, unfinished: {"x"}})
    assert built.excluded == {revoked: "permission revoked", unfinished: "no attempts recorded"}
    used = {t for d in built.datasets.values() for t in d.source_task_ids}
    assert used == set(links) - {revoked}


def test_a_family_cannot_move_between_training_and_testing(
    reader: Session, curator: Session, store: RowStore
) -> None:
    links = record(reader, distinct_cases(40))
    first = build(curator, store, links)
    assert not build(curator, store, links).excluded, "the same plan must give the same splits"

    second = build(curator, store, links, SplitPlan(salt="v2", shares=SHARES))
    assert second.exclusion_counts["family moved split"] > 0
    for split, dataset in second.datasets.items():
        for other, earlier in first.datasets.items():
            if other is not split:
                assert not set(dataset.source_task_ids) & set(earlier.source_task_ids)


def test_the_trainer_sees_training_rows_only(
    reader: Session, curator: Session, trainer: Session, store: RowStore
) -> None:
    datasets = build(curator, store, record(reader, generate_cases(1, 60))).datasets
    for split in (Split.TRAIN, Split.VALIDATION):
        assert store.load(trainer, datasets[split].record_id)
    for split in (Split.RELEASE, Split.RETENTION):
        with pytest.raises(PolicyViolation):
            store.load(trainer, datasets[split].record_id)
    assert {d.split for d in trainer.all(DatasetVersion)} == {Split.TRAIN, Split.VALIDATION}


def test_a_releaser_cannot_read_customer_rows(
    ledger: Ledger, policy: AccessPolicy, reader: Session, curator: Session, store: RowStore
) -> None:
    built = build(curator, store, record(reader, distinct_cases(10)))
    releaser = ledger.session(policy, next(i for i in policy.identities if i.name == "releaser"))
    with pytest.raises(PolicyViolation):
        store.load(releaser, built.datasets[Split.TRAIN].record_id)


def test_altered_rows_are_refused(
    reader: Session, curator: Session, store: RowStore, tmp_path: Path
) -> None:
    built = build(curator, store, record(reader, generate_cases(1, 20)))
    dataset = built.datasets[Split.TRAIN]
    path = tmp_path / "rows" / f"{dataset.content.removeprefix('sha256:')}.jsonl"
    path.write_text(path.read_text().replace('"success":true', '"success":false', 1))
    with pytest.raises(ContractError) as caught:
        store.load(curator, dataset.record_id)
    assert caught.value.code == "content_mismatch"


def test_a_revocation_finds_every_affected_dataset_trial_and_release(
    ledger: Ledger,
    policy: AccessPolicy,
    reader: Session,
    curator: Session,
    trainer: Session,
    evaluator: Session,
    store: RowStore,
) -> None:
    built = build(curator, store, record(reader, generate_cases(1, 60)))
    train = built.datasets[Split.TRAIN]

    def trial(parent: str, dataset: DatasetVersion, candidate: str) -> Trial:
        made = Trial(
            scope_id=SCOPE,
            provenance=PROVENANCE,
            method=Method.SFT,
            parent_model=parent,
            dataset_id=dataset.record_id,
            seed=1,
            status=TrialStatus.COMPLETED,
            candidate_model=candidate,
        )
        trainer.append(made)
        return made

    # The second trial uses clean data but starts from the first trial's model.
    other = built.datasets[Split.VALIDATION]
    later = trial("m1", other, "m2")
    first = trial("base", train, "m1")
    trial("base", other, "clean")
    releaser = ledger.session(policy, next(i for i in policy.identities if i.name == "releaser"))
    tested = Evaluation(
        scope_id=SCOPE,
        provenance=PROVENANCE,
        model="m2",
        dataset_id=built.datasets[Split.RELEASE].record_id,
        split=Split.RELEASE,
        grader_version="v2",
        case_count=1,
        metrics={"accepted": 1},
        acceptance_policy_digest="sha256:" + "0" * 64,
    )
    evaluator.append(tested)
    release = Release(
        scope_id=SCOPE,
        provenance=PROVENANCE,
        decision=ReleaseDecision.ROLLBACK,
        mode=ReleaseMode.MANUAL,
        # A release names a bundle, and only the evaluation knows the model inside.
        model="bundle-of-m2",
        evaluation_id=tested.record_id,
        previous_model="base",
        acceptance_policy_digest="sha256:" + "0" * 64,
        reason="test",
    )
    releaser.append(release)

    affected = affected_by(evaluator, train.source_task_ids[0])
    assert affected.datasets == (train.record_id,)
    assert set(affected.trials) == {first.record_id, later.record_id}
    assert affected.models == ("m1", "m2")
    assert affected.releases == (release.record_id,)
    with pytest.raises(PolicyViolation, match="role_denied"):
        affected_by(curator, train.source_task_ids[0])


@pytest.mark.parametrize("shared", ["request", "person"])
def test_a_later_batch_does_not_cross_to_another_split(
    reader: Session, curator: Session, store: RowStore, shared: str
) -> None:
    """Another person asks the same, or the same person asks something else, in a second batch."""
    first = distinct_cases(40)
    built = build(curator, store, record(reader, first))
    ref_of = {t.record_id: t.source_ref for t in reader.all(Task)}
    side = {ref_of[t]: s for s, d in built.datasets.items() for t in d.source_task_ids}
    links: dict[str, set[Hashable]] = {}
    for number, case in enumerate(first):
        about = {"case_id": f"again-{case.case_id}"}
        said = case.inputs["message"] if shared == "request" else f"something else {number}"
        inputs = {**case.inputs, "message": said}
        task, result, _ = capture(
            reader, case.model_copy(update={**about, "inputs": inputs}), careful_agent
        )
        store_outcome(reader, task, succeeded(result))
        # Each family now also has a link that comes first, and so another name.
        links[task.record_id] = {f"A-{number}", *({case.family} if shared == "person" else ())}
    again = build(curator, store, links)
    assert again.exclusion_counts["family moved split"] > 5
    refs = {t.record_id: t.source_ref.removeprefix("again-") for t in reader.all(Task)}
    for split, dataset in again.datasets.items():
        assert all(side.get(refs[t], split) is split for t in dataset.source_task_ids)
    assert sum(len(d.source_task_ids) for d in again.datasets.values()) > 5
