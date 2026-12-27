import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from autonode_core.cli import load_definition
from autonode_core.contracts import Event, Outcome, Provenance, Task, parse_record
from autonode_core.policy import AccessPolicy, Identity
from autonode_core.store import Ledger, Session
from autonode_core.workflows import TaskSpec

EXAMPLES = Path(__file__).parent.parent / "examples" / "helpdesk"
PROVENANCE = Provenance(source="simulator", producer="test")


def example(name: str) -> dict[str, Any]:
    raw: dict[str, Any] = json.loads((EXAMPLES / name).read_text())
    return raw


@pytest.fixture
def policy() -> AccessPolicy:
    return load_definition(AccessPolicy, EXAMPLES / "access_policy.json")


@pytest.fixture
def spec() -> TaskSpec:
    return load_definition(TaskSpec, EXAMPLES / "task_spec.json")


@pytest.fixture
def ledger() -> Iterator[Ledger]:
    with Ledger() as opened:
        yield opened


def identity(policy: AccessPolicy, name: str) -> Identity:
    return next(i for i in policy.identities if i.name == name)


@pytest.fixture
def reader(ledger: Ledger, policy: AccessPolicy) -> Session:
    return ledger.session(policy, identity(policy, "capture"))


@pytest.fixture
def curator(ledger: Ledger, policy: AccessPolicy) -> Session:
    return ledger.session(policy, identity(policy, "curator"))


@pytest.fixture
def trainer(ledger: Ledger, policy: AccessPolicy) -> Session:
    return ledger.session(policy, identity(policy, "trainer"))


@pytest.fixture
def evaluator(ledger: Ledger, policy: AccessPolicy) -> Session:
    return ledger.session(policy, identity(policy, "evaluator"))


@pytest.fixture
def task() -> Task:
    record = parse_record(example("valid/1_task.json")).record
    assert isinstance(record, Task)
    return record


@pytest.fixture
def event() -> Event:
    record = parse_record(example("valid/2_event.json")).record
    assert isinstance(record, Event)
    return record


@pytest.fixture
def outcome() -> Outcome:
    record = parse_record(example("valid/4_outcome.json")).record
    assert isinstance(record, Outcome)
    return record


@pytest.fixture
def correction() -> Outcome:
    record = parse_record(example("valid/5_outcome_correction.json")).record
    assert isinstance(record, Outcome)
    return record
