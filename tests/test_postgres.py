"""What PostgreSQL must enforce by itself, even against a client that skips the ledger's checks."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from conftest import POSTGRES, SCOPES, as_login, fresh_postgres, identity

from autonode_core.contracts import Task
from autonode_core.errors import AutoNodeError, PolicyViolation
from autonode_core.policy import AccessPolicy
from autonode_core.store import Ledger, prepare_postgres

if not POSTGRES:
    pytest.skip("AUTONODE_TEST_POSTGRES is not set", allow_module_level=True)

import psycopg

INSERT = (
    "INSERT INTO records (scope_id, record_type, record_id, retry_key, content_digest, body)"
    " VALUES (%s, 'task', %s, %s, 'x', '{}')"
)


@pytest.fixture
def url() -> str:
    return fresh_postgres(SCOPES)


@pytest.fixture
def raw(url: str) -> Iterator[Any]:
    """A connection with the login's own rights and none of our code in between."""
    with psycopg.connect(url, autocommit=True) as connection:
        yield connection


def test_a_login_sees_and_writes_only_its_own_customers(url: str, raw: Any) -> None:
    prepare_postgres(POSTGRES or "", "autonode_app", ["demo_customer"])
    with psycopg.connect(POSTGRES or "", autocommit=True) as admin:
        if not admin.execute("SELECT 1 FROM pg_roles WHERE rolname = 'autonode_two'").fetchone():
            admin.execute("CREATE ROLE autonode_two LOGIN PASSWORD 'test'")
    prepare_postgres(POSTGRES or "", "autonode_two", ["another_customer"])
    raw.execute(INSERT, ("demo_customer", "a", "a"))
    with psycopg.connect(as_login("autonode_two"), autocommit=True) as other:
        assert other.execute("SELECT count(*) FROM records").fetchone() == (0,)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            other.execute(INSERT, ("demo_customer", "b", "b"))
        # The same id for another customer is no conflict, so nothing gives away that it exists.
        other.execute(INSERT, ("another_customer", "a", "a"))
    assert raw.execute("SELECT count(*) FROM records").fetchone() == (1,)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE records SET body = '{}'",
        "DELETE FROM records",
        "TRUNCATE records",
        "ALTER TABLE records DISABLE ROW LEVEL SECURITY",
        "DROP TABLE records",
        "SELECT * FROM autonode_logins",
        "INSERT INTO autonode_logins VALUES ('autonode_app', 'someone_else')",
        "INSERT INTO records (position, scope_id, record_type, record_id, retry_key,"
        " content_digest, body) OVERRIDING SYSTEM VALUE"
        " VALUES (1, 'demo_customer', 'task', 'z', 'z', 'x', '{}')",
    ],
)
def test_a_login_cannot_change_history_or_its_own_rights(raw: Any, statement: str) -> None:
    raw.execute(INSERT, ("demo_customer", "a", "a"))
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        raw.execute(statement)


@pytest.mark.parametrize("statement", ["UPDATE records SET body = ''", "TRUNCATE records"])
def test_even_the_owner_cannot_edit_records_by_accident(raw: Any, statement: str) -> None:
    raw.execute(INSERT, ("demo_customer", "a", "a"))
    with (
        psycopg.connect(POSTGRES or "") as admin,
        pytest.raises(psycopg.errors.RaiseException, match="append-only"),
    ):
        admin.execute(statement)


def test_a_policy_for_a_customer_the_login_may_not_see(policy: AccessPolicy, task: Task) -> None:
    with Ledger(fresh_postgres(["another_customer"])) as ledger:
        session = ledger.session(policy, identity(policy, "capture"))
        with pytest.raises(PolicyViolation, match="cross_scope"):
            session.append(task)
        assert session.all(Task) == []


def test_the_owner_is_refused_and_so_is_an_empty_database(url: str) -> None:
    with pytest.raises(AutoNodeError, match="unsafe_login"):
        Ledger(POSTGRES or "")
    with psycopg.connect(POSTGRES or "", autocommit=True) as admin:
        admin.execute("DROP TABLE records")
    with pytest.raises(AutoNodeError, match="not_prepared"):
        Ledger(url)


def test_several_machines_can_write_at_once(url: str, policy: AccessPolicy, task: Task) -> None:
    def write(worker: int) -> list[int]:
        with Ledger(url) as ledger:
            session = ledger.session(policy, identity(policy, "capture"))
            made = [
                task.model_copy(update={"record_id": name, "source_ref": name})
                for name in (f"{worker}-{number}" for number in range(25))
            ]
            return [session.append(record).position for record in made]

    with ThreadPoolExecutor(6) as pool:
        positions = [position for some in pool.map(write, range(6)) for position in some]
    assert len(set(positions)) == 150


def test_a_record_behind_a_cutoff_cannot_appear(url: str, policy: AccessPolicy, task: Task) -> None:
    """While one writer has not finished, another for the same customer waits."""
    with Ledger(url) as one, Ledger(url) as two:
        first = one.session(policy, identity(policy, "capture"))
        second = two.session(policy, identity(policy, "capture"))
        made = task.model_copy(update={"record_id": "late", "source_ref": "late"})
        with ThreadPoolExecutor(1) as pool:
            with first._db.writing("demo_customer", keep=False):
                waiting = pool.submit(second.append, made)
                with pytest.raises(TimeoutError):
                    waiting.result(timeout=0.5)
            assert waiting.result(timeout=5).record == made


def test_a_lost_connection_is_opened_again(url: str, policy: AccessPolicy, task: Task) -> None:
    with Ledger(url) as ledger:
        session = ledger.session(policy, identity(policy, "capture"))
        session.append(task)
        with psycopg.connect(POSTGRES or "", autocommit=True) as admin:
            admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity"
                " WHERE usename = 'autonode_app'"
            )
        with pytest.raises(psycopg.OperationalError):
            session.get(task.record_id)
        # Safe to repeat, because the same write twice is stored once.
        assert session.append(task).duplicate
