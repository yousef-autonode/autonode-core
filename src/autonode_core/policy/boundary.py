"""The last check before anything reaches a model."""

import json
from collections.abc import Iterator
from typing import Any

from pydantic import JsonValue

from autonode_core.contracts.records import PrivateEvidence, Task
from autonode_core.errors import PolicyViolation
from autonode_core.workflows.spec import TaskSpec

# Shorter values such as "yes" or "closed" appear in ordinary text, so matching them would
# reject valid requests. They are still blocked by field name.
MINIMUM_MATCH_LENGTH = 8


def build_model_request(spec: TaskSpec, task: Task) -> dict[str, Any]:
    spec.check_task(task)
    return {"task": spec.public_view(), "inputs": dict(task.inputs)}


def check_model_request(
    spec: TaskSpec,
    request: JsonValue,
    evidence: PrivateEvidence | None = None,
    task: Task | None = None,
) -> None:
    """Reject a request holding a private field, or a private value under any other name.

    Values that the given task already shows in its public inputs are not leaks: an answer often
    repeats something the customer asked for.

    Value matching ignores case and spacing. It does not catch paraphrases, encodings or values
    shorter than MINIMUM_MATCH_LENGTH; keeping private evidence out of reach is the real control.
    """
    private_names = {f.name for f in spec.private_fields} | {"grader_ref", "outcome_source"}
    if evidence is not None:
        private_names |= set(evidence.values)
    for name in _keys(request):
        if name.casefold() in private_names:
            raise PolicyViolation("private_field_in_request", name)

    if evidence is None:
        return
    text = _normalise(" ".join(_leaves(request)))
    public = _normalise(" ".join(_leaves(task.inputs))) if task is not None else ""
    for name, value in evidence.values.items():
        for leaf in _leaves(value):
            needle = _normalise(leaf)
            if len(needle) < MINIMUM_MATCH_LENGTH or needle in public:
                continue
            if needle in text:
                raise PolicyViolation("private_value_in_request", f"value of {name}")


def _normalise(text: str) -> str:
    return "".join(text.casefold().split())


def _keys(value: JsonValue) -> Iterator[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _keys(child)


def _leaves(value: JsonValue) -> Iterator[str]:
    if isinstance(value, dict):
        for child in value.values():
            yield from _leaves(child)
    elif isinstance(value, list):
        for child in value:
            yield from _leaves(child)
    else:
        yield value if isinstance(value, str) else json.dumps(value)
