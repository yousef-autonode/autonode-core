import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest

from autonode_core.cli import load_definition
from autonode_core.contracts import Event, Outcome, Provenance, Task, parse_record
from autonode_core.policy import AccessPolicy, Identity
from autonode_core.store import Ledger, Session, prepare_postgres
from autonode_core.workflows import TaskSpec

EXAMPLES = Path(__file__).parent.parent / "examples" / "helpdesk"
PROVENANCE = Provenance(source="simulator", producer="test")


def example(name: str) -> dict[str, Any]:
    raw: dict[str, Any] = json.loads((EXAMPLES / name).read_text())
    return raw


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """There is one PostgreSQL server, so with pytest -n one process must do all its tests."""
    for item in items:
        if "postgres" in item.nodeid:
            item.add_marker(pytest.mark.xdist_group("postgres"))


@pytest.fixture
def policy() -> AccessPolicy:
    return load_definition(AccessPolicy, EXAMPLES / "access_policy.json")


@pytest.fixture
def spec() -> TaskSpec:
    return load_definition(TaskSpec, EXAMPLES / "task_spec.json")


# The address of a throwaway PostgreSQL server, as its administrator. Without it, the ledger is
# tested with SQLite only. CI always sets it.
POSTGRES = os.environ.get("AUTONODE_TEST_POSTGRES")
SCOPES = ["demo_customer", "other"]


def fresh_postgres(scope_ids: list[str], login: str = "autonode_app") -> str:
    """An empty ledger on the test server, and the address for a login that may use it."""
    import psycopg

    assert POSTGRES is not None
    with psycopg.connect(POSTGRES, autocommit=True) as admin:
        admin.execute("DROP TABLE IF EXISTS records, autonode_logins")
        if not admin.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (login,)).fetchone():
            admin.execute(f"CREATE ROLE {login} LOGIN PASSWORD 'test'")
    prepare_postgres(POSTGRES, login, scope_ids)
    return as_login(login)


def as_login(login: str) -> str:
    parts = urlsplit(POSTGRES or "")
    return urlunsplit(parts._replace(netloc=f"{login}:test@{parts.hostname}:{parts.port}"))


@pytest.fixture(params=["sqlite", "postgres"] if POSTGRES else ["sqlite"])
def ledger(request: pytest.FixtureRequest) -> Iterator[Ledger]:
    place = ":memory:" if request.param == "sqlite" else fresh_postgres(SCOPES)
    with Ledger(place) as opened:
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


# For the whole loop. Imported late, because the module needs this one.


@pytest.fixture
def gpu(tmp_path: Path) -> Any:
    from laptop import Laptop

    return Laptop(tmp_path)


@pytest.fixture(scope="session")
def exams(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from laptop import write_sealed

    return write_sealed(tmp_path_factory.mktemp("exams"))


@pytest.fixture
def make(tmp_path: Path, policy: AccessPolicy, gpu: Any, exams: Path) -> Any:
    from laptop import desks

    return desks(tmp_path, gpu, policy, exams)
