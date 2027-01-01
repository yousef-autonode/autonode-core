"""Reading records written under an older schema.

A migration moves one version forward and must preserve meaning: where the old schema did not
say something, the result says it is unknown instead of filling in a guess. The stored original
is never rewritten; callers get its digest alongside the upgraded record.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from autonode_core.contracts.base import digest_of
from autonode_core.contracts.kinds import RECORD_TYPES
from autonode_core.contracts.records import Record
from autonode_core.errors import ContractError

Raw = dict[str, Any]


@dataclass(frozen=True)
class ParsedRecord:
    record: Record
    original_version: int
    original_digest: str


def _event_1_to_2(raw: Raw) -> Raw:
    """v1 numbered attempts per task, kept tool fields flat, and did not track completeness."""
    attempt = raw.pop("attempt")
    raw["attempt_id"] = f"{raw['task_id']}/attempt-{attempt}"
    payload = dict(raw.pop("data"))
    for name in ("tool_name", "tool_args"):
        if name in raw:
            if name in payload:
                raise ValueError(f"{name} appears both as a field and in data")
            payload[name] = raw.pop(name)
    raw["payload"] = payload
    raw["complete"] = None
    return raw


MIGRATIONS: dict[tuple[str, int], Callable[[Raw], Raw]] = {("event", 1): _event_1_to_2}


def parse_record(raw: Any) -> ParsedRecord:
    """Validate a raw record, upgrading it to the current schema first if it is older."""
    if not isinstance(raw, dict):
        raise ContractError("invalid_record", "a record must be an object")
    record_type, version = raw.get("record_type"), raw.get("schema_version")
    cls = RECORD_TYPES.get(record_type) if isinstance(record_type, str) else None
    if cls is None:
        raise ContractError("unknown_record_type", f"{record_type!r}")
    if type(version) is not int or not 1 <= version <= cls.current_version:
        raise ContractError(
            "unsupported_schema_version",
            f"{record_type} {version!r}; this build reads 1 to {cls.current_version}",
        )
    try:
        original_digest = digest_of(raw)
        upgraded = copy.deepcopy(raw)
        for step in range(version, cls.current_version):
            upgraded = MIGRATIONS[(cls.model_fields["record_type"].default, step)](upgraded)
            upgraded["schema_version"] = step + 1
        record = cls.model_validate(upgraded)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or 'record'}: {item['msg']}"
            for item in error.errors(include_input=False, include_url=False)
        )
        raise ContractError("invalid_record", f"{record_type}: {problems}") from None
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError(
            "migration_failed" if version < cls.current_version else "invalid_record",
            f"{record_type} version {version}: {type(error).__name__} {error}",
        ) from None
    return ParsedRecord(record, version, original_digest)
