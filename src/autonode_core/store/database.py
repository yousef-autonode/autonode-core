"""The two databases a ledger can live in: a SQLite file, or a shared PostgreSQL server."""

import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

from autonode_core.errors import ConflictError, ContractError, PolicyViolation


class Database(Protocol):
    """Statements use ? for values. Safe to share between threads."""

    def execute(self, sql: str, values: Sequence[Any] = ()) -> list[tuple[Any, ...]]: ...

    def writing(self, scope_id: str, keep: bool) -> Any:
        """A context in which nobody else writes to this scope. keep=False undoes everything."""
        ...

    def close(self) -> None: ...


_SQLITE = """
CREATE TABLE IF NOT EXISTS records (
    position INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id TEXT NOT NULL,
    record_type TEXT NOT NULL,
    record_id TEXT NOT NULL,
    retry_key TEXT NOT NULL,
    content_digest TEXT NOT NULL,
    task_id TEXT,
    supersedes TEXT,
    body TEXT NOT NULL,
    UNIQUE (scope_id, record_id),
    UNIQUE (scope_id, record_type, retry_key),
    UNIQUE (scope_id, supersedes)
);
CREATE INDEX IF NOT EXISTS records_by_task ON records (scope_id, record_type, task_id, position);
CREATE TRIGGER IF NOT EXISTS records_no_update BEFORE UPDATE ON records
BEGIN SELECT RAISE(ABORT, 'records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS records_no_delete BEFORE DELETE ON records
BEGIN SELECT RAISE(ABORT, 'records are append-only'); END;
"""


class SQLite:
    def __init__(self, path: str | Path) -> None:
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        # The connection is shared, so only one thread may use it at a time.
        self._lock = threading.RLock()
        self._db.executescript(_SQLITE)

    def execute(self, sql: str, values: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            try:
                return self._db.execute(sql, values).fetchall()
            except sqlite3.IntegrityError:
                raise ConflictError("already_stored", "this breaks a uniqueness rule") from None

    @contextmanager
    def writing(self, scope_id: str, keep: bool) -> Iterator[None]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT" if keep else "ROLLBACK")

    def close(self) -> None:
        self._db.close()


# Which login may see which customer is decided by the server, not by what a client claims.
_POSTGRES = """
CREATE TABLE IF NOT EXISTS autonode_logins (
    login TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    PRIMARY KEY (login, scope_id)
);
CREATE OR REPLACE FUNCTION autonode_allows(wanted TEXT) RETURNS BOOLEAN
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = {schema}, pg_temp
AS $$ SELECT EXISTS (
    SELECT 1 FROM autonode_logins WHERE login = session_user AND scope_id = wanted
) $$;
CREATE TABLE IF NOT EXISTS records (
    position BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    scope_id TEXT NOT NULL,
    record_type TEXT NOT NULL,
    record_id TEXT NOT NULL,
    retry_key TEXT NOT NULL,
    content_digest TEXT NOT NULL,
    task_id TEXT,
    supersedes TEXT,
    body TEXT NOT NULL,
    UNIQUE (scope_id, record_id),
    UNIQUE (scope_id, record_type, retry_key),
    UNIQUE (scope_id, supersedes)
);
CREATE INDEX IF NOT EXISTS records_by_task ON records (scope_id, record_type, task_id, position);
CREATE OR REPLACE FUNCTION autonode_append_only() RETURNS TRIGGER LANGUAGE plpgsql
AS $$ BEGIN RAISE EXCEPTION 'records are append-only'; END $$;
CREATE OR REPLACE TRIGGER records_append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON records
FOR EACH STATEMENT EXECUTE FUNCTION autonode_append_only();
ALTER TABLE records ENABLE ROW LEVEL SECURITY;
ALTER TABLE records FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS records_by_login ON records;
CREATE POLICY records_by_login ON records
    USING (autonode_allows(scope_id)) WITH CHECK (autonode_allows(scope_id));
REVOKE ALL ON records, autonode_logins FROM PUBLIC;
"""


def prepare_postgres(admin_url: str, login: str, scope_ids: Sequence[str]) -> None:
    """Create the tables and let an existing login work in these scopes, and in no others.

    Run it as the database's owner. The ledger itself must use the login, not the owner.
    """
    import psycopg
    from psycopg import sql

    with psycopg.connect(admin_url) as connection:
        row = connection.execute("SELECT current_schema()").fetchone()
        assert row is not None
        schema = sql.Identifier(row[0])
        connection.execute(sql.SQL(_POSTGRES).format(schema=schema))
        connection.execute(
            # Not position: a login must not choose where in the order a record goes.
            sql.SQL(
                "GRANT SELECT, INSERT (scope_id, record_type, record_id, retry_key,"
                " content_digest, task_id, supersedes, body) ON records TO {}"
            ).format(sql.Identifier(login))
        )
        connection.execute("DELETE FROM autonode_logins WHERE login = %s", (login,))
        for scope_id in scope_ids:
            connection.execute("INSERT INTO autonode_logins VALUES (%s, %s)", (login, scope_id))


class PostgreSQL:
    def __init__(self, url: str) -> None:
        self._url = url
        self._lock = threading.RLock()
        self._in_transaction = False
        self._db = self._connect()

    def _connect(self) -> Any:
        import psycopg

        connection = psycopg.connect(self._url, autocommit=True)
        # Such a login ignores the row policies, or could switch them off.
        unsafe = connection.execute(
            "SELECT rolsuper OR rolbypassrls OR EXISTS (SELECT 1 FROM pg_class"
            " WHERE oid = to_regclass('records') AND pg_has_role(relowner, 'MEMBER'))"
            " FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
        if unsafe is None or unsafe[0]:
            connection.close()
            raise PolicyViolation("unsafe_login", "use a login that does not own the ledger")
        ready = connection.execute("SELECT to_regclass('records') IS NOT NULL").fetchone()
        if ready is None or not ready[0]:
            connection.close()
            raise ContractError("not_prepared", "run prepare_postgres first")
        return connection

    def execute(self, sql: str, values: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        import psycopg

        with self._lock:
            # Never in the middle of a transaction, whose first half would be lost.
            if self._db.closed and not self._in_transaction:
                self._db = self._connect()
            try:
                cursor = self._db.execute(sql.replace("?", "%s"), values)
                return cursor.fetchall() if cursor.description else []
            except psycopg.errors.UniqueViolation:
                raise ConflictError("already_stored", "this breaks a uniqueness rule") from None
            except psycopg.errors.InsufficientPrivilege:
                raise PolicyViolation("cross_scope", "this login may not do that") from None

    @contextmanager
    def writing(self, scope_id: str, keep: bool) -> Iterator[None]:
        with self._lock:
            self.execute("BEGIN")
            self._in_transaction = True
            try:
                # One writer at a time, so positions become visible in order. Otherwise a record
                # could appear behind a cutoff that was already taken.
                self.execute("SELECT pg_advisory_xact_lock(hashtextextended(?, 0))", (scope_id,))
                yield
                self.execute("COMMIT" if keep else "ROLLBACK")
            except BaseException:
                if not self._db.closed:
                    self._db.rollback()
                raise
            finally:
                self._in_transaction = False

    def close(self) -> None:
        self._db.close()


def open_database(place: str | Path) -> Database:
    if isinstance(place, str) and place.startswith(("postgresql://", "postgres://")):
        return PostgreSQL(place)
    return SQLite(place)
