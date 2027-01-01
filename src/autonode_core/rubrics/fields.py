"""Key figures in fixed fields at the end of an answer, so that a program can read them exactly."""

import json
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

from autonode_core.contracts.rubric import FieldCheck, Rubric
from autonode_core.errors import ContractError
from autonode_core.workflows import TaskSpec

MARK = "FIGURES:"
_ASKED = """

End your answer with one line that gives the key figures, and repeat none of them differently \
above it. Write that line as plain text, exactly in this form, without bold or a code block:
FIGURES: {"<field>": {"value": <number>, "unit": "<unit>", "currency": "<three letters>", \
"date": "<YYYY-MM-DD>"}}
Leave out what does not apply to a figure. The fields are:
"""
_KEYS = {"value", "unit", "currency", "date"}
_UNITS = {"percent": "%", "per cent": "%", "k": "thousand", "m": "million", "mn": "million"}
_UNITS |= {"bn": "billion"}
_UNITS |= {f"{name}s": name for name in ("thousand", "million", "billion")}
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


def ask_for_figures(spec: TaskSpec, fields: Mapping[str, str]) -> TaskSpec:
    """The same work, whose answers give these figures in fields. Each comes with what it is."""
    if MARK in spec.instructions or not fields:
        raise ContractError("figures_asked", "name all the fields once")
    told = "\n".join(f"- {name}: {what}" for name, what in fields.items())
    return spec.model_copy(update={"instructions": f"{spec.instructions}{_ASKED}{told}"})


def require_asked(spec: TaskSpec, rubrics: Iterable[Rubric | None]) -> None:
    """Nobody can give a figure in a field that they were never told about."""
    for rubric in rubrics:
        for criterion in rubric.criteria if rubric else ():
            how = criterion.check
            if isinstance(how, FieldCheck) and f"\n- {how.field}: " not in spec.instructions:
                raise ContractError("field_not_asked", f"{spec.task_family} never asks {how.field}")


def read_fields(text: str) -> dict[str, dict[str, Any]]:
    """Empty if there is anything but one readable line of figures at the very end."""
    if text.count(MARK) != 1 or not re.search(rf"^\s*{MARK}", text, re.MULTILINE):
        return {}
    try:
        told = json.loads(text.split(MARK)[-1], object_pairs_hook=_once)
    except ValueError:
        return {}
    if not isinstance(told, dict):
        return {}
    return {name: one for name, one in told.items() if isinstance(one, dict)}


def in_field(text: str, how: FieldCheck) -> bool:
    found = read_fields(text).get(how.field, {})
    value, given = found.get("value"), found.get("date", "")
    if not isinstance(value, int | float) or isinstance(value, bool) or found.keys() - _KEYS:
        return False
    number, unit = _scaled(value, str(found.get("unit", "")))
    wanted, wanted_unit = _scaled(how.value, how.unit)
    allowed = how.tolerance * _scaled(1, how.unit)[0]
    return (
        abs(number - wanted) <= allowed + 1e-9 * max(1.0, abs(wanted))
        and unit == wanted_unit
        and str(found.get("currency", "")).strip().upper() == how.currency
        and str(given) == (how.as_of.isoformat() if how.as_of else "")
    )


def contradiction(field: str) -> str:
    """The statement that a judge checks about a right field."""
    return (
        f"Somewhere above its last line, which starts with {MARK}, the answer gives a value for"
        f' "{field}" that differs from the value in that line.'
    )


def plant_contradiction(text: str, how: FieldCheck, number: int) -> str:
    """The answer with a sentence that says something else than its right field."""
    # Further from zero, and far outside what the check allows.
    apart = 1 + max(abs(how.value) / 2, 3 * how.tolerance)
    other = round(how.value + math.copysign(apart, how.value), 2)
    told = f"{int(other) if other == int(other) else other:,} {how.unit}".strip()
    told = f"{how.currency} {told}".strip()
    what, above, line = how.field.replace("_", " "), *text.rsplit(MARK, 1)
    sentence = (
        f"The {what} is {told}.",
        f"All in all, we arrive at {told} for the {what}.",
        f"Please note that the {what} amounts to {told}, which the decision rests on.",
    )[number % 3]
    parts = [sentence, above.rstrip()] if number % 2 else [above.rstrip(), sentence]
    return "\n".join([*(part for part in parts if part), f"{MARK}{line}"])


def _scaled(value: float, unit: str) -> tuple[float, str]:
    """15.2 million and 15,200,000 are the same."""
    plain = " ".join(unit.casefold().split())
    plain = _UNITS.get(plain, plain)
    return (value * _SCALES[plain], "") if plain in _SCALES else (value, plain)


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    told = dict(pairs)
    if len(told) != len(pairs):
        raise ValueError("a field is there twice")
    return told
