"""Who may use the library's website, and by which code."""

import json
import secrets
from hashlib import sha256
from pathlib import Path

from autonode_core.contracts.base import Contract, Digest, Identifier
from autonode_core.errors import ContractError


class Person(Contract):
    name: Identifier
    # Approvers also need an identity of this name, with that role, in the access policy.
    approves: bool = False
    # Of the code. The code itself is shown once and kept nowhere.
    code: Digest


class People:
    def __init__(self, path: Path) -> None:
        self._path = path

    def all(self) -> dict[str, Person]:
        if not self._path.exists():
            return {}
        told = json.loads(self._path.read_text(encoding="utf-8"))
        return {name: Person.model_validate(one) for name, one in told.items()}

    def add(self, name: str, approves: bool = False) -> str:
        """Returns the code to give to this person. For somebody known, it replaces the old one."""
        code = secrets.token_urlsafe(16)
        person = Person(name=name, approves=approves, code=_mark(code))
        self._write({**self.all(), name: person})
        return code

    def remove(self, name: str) -> None:
        known = self.all()
        if name not in known:
            raise ContractError("unknown_person", name)
        self._write({other: one for other, one in known.items() if other != name})

    def find(self, code: str) -> Person | None:
        mark = _mark(code.strip())
        for person in self.all().values():
            if secrets.compare_digest(person.code, mark):
                return person
        return None

    def _write(self, people: dict[str, Person]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = self._path.with_name(self._path.name + ".part")
        unfinished.write_text(
            json.dumps({name: one.model_dump() for name, one in people.items()}), encoding="utf-8"
        )
        unfinished.replace(self._path)


def _mark(code: str) -> str:
    return "sha256:" + sha256(code.encode()).hexdigest()
