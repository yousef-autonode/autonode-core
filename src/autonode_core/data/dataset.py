"""Turning stored tasks into separate, reproducible datasets."""

from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import JsonValue

from autonode_core.capture.trajectory import Trajectory, reconstruct
from autonode_core.contracts.base import Contract, Identifier, digest_of
from autonode_core.contracts.records import (
    DatasetVersion,
    Event,
    EventKind,
    Provenance,
    Record,
    Split,
)
from autonode_core.data.splits import SplitPlan, group_families
from autonode_core.errors import ContractError, PolicyViolation
from autonode_core.policy.access import Role, Use
from autonode_core.store.ledger import Session


class Row(Contract):
    """One example, traceable to the task, events and outcome it came from."""

    row_id: Identifier
    family: Identifier
    task_id: Identifier
    outcome_id: Identifier
    event_ids: tuple[Identifier, ...]
    fields: dict[str, JsonValue]
    derived_from: Identifier | None = None

    def derive(self, name: str, fields: dict[str, JsonValue]) -> "Row":
        """A variant, such as a teacher answer. It stays in its parent's family and split."""
        return self.model_copy(
            update={
                "row_id": f"{self.row_id}/{name}",
                "fields": fields,
                "derived_from": self.row_id,
            }
        )


@dataclass(frozen=True)
class Built:
    datasets: dict[Split, DatasetVersion]
    # Why each excluded task was left out.
    excluded: dict[str, str] = field(default_factory=dict)

    @property
    def exclusion_counts(self) -> Counter[str]:
        return Counter(self.excluded.values())


class RowStore:
    """Dataset contents, stored by digest. Checks the digest and the reader on every load."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def put(self, rows: Sequence[Row]) -> str:
        digest = digest_of([row.model_dump(mode="json") for row in rows])
        self._root.mkdir(parents=True, exist_ok=True)
        text = "".join(row.model_dump_json() + "\n" for row in rows)
        self._path(digest).write_text(text, encoding="utf-8")
        return digest

    def load(self, session: Session, dataset_id: str) -> list[Row]:
        # The session already refuses a trainer any dataset outside training and validation.
        dataset = session.get(dataset_id)
        if not isinstance(dataset, DatasetVersion):
            raise ContractError("not_a_dataset", dataset_id)
        if session.identity.role is Role.RELEASER:
            raise PolicyViolation("role_denied", "a releaser cannot read customer rows")
        lines = self._path(dataset.content).read_text(encoding="utf-8").splitlines()
        rows = [Row.model_validate_json(line) for line in lines]
        if digest_of([row.model_dump(mode="json") for row in rows]) != dataset.content:
            raise ContractError("content_mismatch", f"dataset {dataset_id} was altered")
        return rows

    def _path(self, digest: str) -> Path:
        return self._root / f"{digest.removeprefix('sha256:')}.jsonl"


def near_key(value: JsonValue) -> str:
    """Equal for texts that differ only in case, punctuation or spacing."""
    text = "".join(c if c.isalnum() else " " for c in str(value).casefold())
    return " ".join(text.split())


def _duplicate_key(task: Record, duplicate_on: Sequence[str]) -> str:
    fields = task.policy_fields()
    # The prefix keeps this from being mistaken for, or named before, a caller's link.
    return "~same:" + digest_of([near_key(fields.get(f"input.{name}")) for name in duplicate_on])


# By task, the kind ("task" or "expertise") and name of everything else it was made from.
Behind = Mapping[str, Collection[tuple[str, str]]]


def build_datasets(
    session: Session,
    store: RowStore,
    task_ids: Sequence[str],
    links: Mapping[str, set[Hashable]],
    duplicate_on: Sequence[str],
    plan: SplitPlan,
    provenance: Provenance,
    screen: Callable[[Mapping[str, Trajectory]], Mapping[str, str]] = lambda _: {},
    origins: Mapping[str, str] | None = None,
    behind: Behind | None = None,
) -> Built:
    """Exclude doubtful tasks, assign whole families to splits, then write one dataset per split.

    links names what ties tasks together, for example the person each one is about.
    duplicate_on names the inputs that make two tasks the same request.
    screen says why any of the otherwise usable tasks are doubtful, as screening.screen does.
    origins names the live task that a task repeats, such as with a correction. The dataset then
    depends on both, so withdrawing the live task finds it. behind names, by task, other live tasks
    and library items that it owes something to.
    """
    origins, behind = origins or {}, behind or {}
    excluded: dict[str, str] = {}
    kept: dict[str, Trajectory] = {}
    for task_id in task_ids:
        trajectory = reconstruct(session, task_id)
        if trajectory.problems:
            excluded[task_id] = trajectory.problems[0].split(": ")[-1]
        elif any(e.kind is EventKind.HANDOFF for e in _last_try(trajectory)):
            # Its steps are spread over conversations that no single model saw as one.
            excluded[task_id] = "several conversations"
        else:
            kept[task_id] = trajectory

    for task_id, why in screen(kept).items():
        excluded[task_id] = why
        del kept[task_id]

    # Families come from every task, including excluded ones that may tie two others together.
    same = {t: _duplicate_key(session.get(t), duplicate_on) for t in task_ids}
    families = group_families({t: {*links.get(t, set()), same[t]} for t in task_ids})
    seen: set[str] = set()
    for task_id in list(kept):
        if same[task_id] in seen:
            excluded[task_id] = "duplicate"
            del kept[task_id]
        seen.add(same[task_id])

    # A family already used for training must never turn up in a sealed test, or the reverse. The
    # links find it when other tasks of the same person, or the same request, come in later.
    ties: dict[str, set[str]] = defaultdict(set)
    for task_id, family in families.items():
        ties[family] |= {digest_of(str(link)) for link in (*links.get(task_id, ()), same[task_id])}
    used: dict[str, set[Split]] = defaultdict(set)
    for old in session.all(DatasetVersion):
        for name in (*old.source_task_ids, *old.links):
            used[name].add(old.split)
    earlier = {
        family: set().union(*(used[tie] for tie in tied if tie in used))
        for family, tied in ties.items()
    }
    for task_id, family in families.items():
        earlier[family] |= used.get(task_id, set())
    for task_id in list(kept):
        family = families[task_id]
        if earlier[family] - {plan.split_of(family)}:
            excluded[task_id] = "family moved split"
            del kept[task_id]

    snapshot = session.take_snapshot(list(kept), provenance)
    rows: dict[Split, list[Row]] = {split: [] for split, share in plan.shares.items() if share}
    for task_id, trajectory in kept.items():
        family = families[task_id]
        rows[plan.split_of(family)].append(_row(session, trajectory, family))

    datasets = {}
    for split, chosen in rows.items():
        chosen.sort(key=lambda row: row.row_id)
        owed = [one for row in chosen for one in behind.get(row.task_id, ())]
        dataset = DatasetVersion(
            scope_id=session.policy.scope_id,
            provenance=provenance,
            snapshot_id=snapshot.record_id,
            split=split,
            content=store.put(chosen),
            row_count=len(chosen),
            source_task_ids=tuple(
                dict.fromkeys(
                    (
                        *(row.task_id for row in chosen),
                        *(origins[row.task_id] for row in chosen if row.task_id in origins),
                        *(name for kind, name in owed if kind == "task"),
                    )
                )
            ),
            source_expertise_ids=tuple(
                sorted({name for kind, name in owed if kind == "expertise"})
            ),
            excluded_count=len(excluded),
            links=tuple(sorted(set().union(*(ties[row.family] for row in chosen)))),
        )
        session.append(dataset)
        datasets[split] = dataset
    return Built(datasets, excluded)


def _last_try(trajectory: Trajectory) -> tuple[Event, ...]:
    return max(trajectory.tries.values(), key=lambda events: events[-1].occurred_at)


def _row(session: Session, trajectory: Trajectory, family: str) -> Row:
    """Holds only the fields the policy allows for training."""
    policy, identity = session.policy, session.identity
    outcome = trajectory.outcome
    assert outcome is not None
    last_attempt = _last_try(trajectory)
    steps: list[JsonValue] = []
    for event in last_attempt:
        allowed = policy.fields_for(identity, event, Use.TRAIN)
        prefix = f"event.{event.kind}."
        values = {name.removeprefix(prefix): value for name, value in allowed.items()}
        steps.append({"kind": event.kind.value, **values})
    fields: dict[str, JsonValue] = {
        "inputs": {
            name.removeprefix("input."): value
            for name, value in policy.fields_for(identity, trajectory.task, Use.TRAIN).items()
        },
        "steps": steps,
        "success": outcome.success,
    }
    return Row(
        row_id=trajectory.task.record_id,
        family=family,
        task_id=trajectory.task.record_id,
        outcome_id=outcome.record_id,
        event_ids=tuple(event.record_id for event in last_attempt),
        fields=fields,
    )
