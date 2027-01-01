"""Tasks that are answered in words, as files that people can write.

A folder holds one folder per task: a text file for each input the task definition names, such as
question.txt, and rubric.csv. Tasks made from the same base are put together with family.txt.
"""

import csv
from collections.abc import Callable, Sequence
from datetime import date
from functools import partial
from pathlib import Path

from pydantic import JsonValue, ValidationError

from autonode_core.contracts.rubric import (
    Criterion,
    FieldCheck,
    FigureCheck,
    Kind,
    Rubric,
    WordsCheck,
)
from autonode_core.environments import Case, Finish, ToolFailure, View, run_attempt
from autonode_core.environments.simulator import State
from autonode_core.errors import ContractError
from autonode_core.loop.workflow import Worked, Workflow
from autonode_core.rubrics.fields import require_asked
from autonode_core.rubrics.grader import RubricGrader
from autonode_core.rubrics.scoring import check
from autonode_core.workflows import TaskSpec

RUBRIC = "rubric.csv"
_COLUMNS = ("kind", "points", "criterion", "evidence", "figure", "tolerance", "near", "words")
# For a figure in a field of its own. A file without such figures can leave them out.
_MORE = ("field", "unit", "currency", "date")
# The row that holds the author's own full answer.
_REFERENCE = "reference"


class NoSystems:
    """For work that only reads and answers. There is nothing to change."""

    revision = "no_systems.v1"
    interactive = True

    def call(self, state: State, tool: str, arguments: dict[str, JsonValue]) -> JsonValue:
        raise ToolFailure(f"there is no {tool}")


def read_rubric(path: Path, author: str, drafted_by: str | None = None) -> Rubric:
    """Several values in near and words are separated by a vertical bar."""
    criteria, reference = [], ""
    with path.open(encoding="utf-8-sig", newline="") as file:
        for number, row in enumerate(csv.DictReader(file), 1):
            if missing := [column for column in _COLUMNS if column not in row]:
                raise ContractError("unreadable_rubric", f"{path}: no column {missing[0]!r}")
            told = {column: (row.get(column) or "").strip() for column in (*_COLUMNS, *_MORE)}
            if told["kind"].lower() == _REFERENCE:
                reference = told["criterion"]
            elif any(told.values()):
                criteria.append(_criterion(path, number, told))
    try:
        rubric = Rubric(
            author=author, drafted_by=drafted_by, reference=reference, criteria=tuple(criteria)
        )
    except ValidationError as problem:
        raise ContractError("unreadable_rubric", f"{path}: {_said(problem)}") from problem
    for one in rubric.criteria:
        if one.wanted and one.check and not check(reference, one.check):
            raise ContractError("unreadable_rubric", f"{path}: the reference misses {one.name}")
    return rubric


def _criterion(path: Path, number: int, told: dict[str, str]) -> Criterion:
    how: FigureCheck | FieldCheck | WordsCheck | None = None
    try:
        if told["figure"] and told["words"]:
            raise ValueError("a criterion is checked by a figure or by words, not both")
        if not told["field"] and any(told[column] for column in _MORE):
            raise ValueError("a unit, currency or date belongs to a figure in a field")
        if told["field"]:
            if told["near"]:
                raise ValueError("a figure is looked for in a field or near words, not both")
            how = FieldCheck(
                field=told["field"],
                value=float(told["figure"].replace(",", "")),
                tolerance=float(told["tolerance"] or 0),
                unit=told["unit"],
                currency=told["currency"],
                as_of=date.fromisoformat(told["date"]) if told["date"] else None,
            )
        elif told["figure"]:
            how = FigureCheck(
                value=float(told["figure"].replace(",", "")),
                tolerance=float(told["tolerance"] or 0),
                near=_several(told["near"]),
            )
        elif told["words"]:
            how = WordsCheck(any_of=_several(told["words"]))
        return Criterion(
            name=f"line_{number}",
            kind=Kind(told["kind"].lower()),
            text=told["criterion"],
            points=int(told["points"] or 0),
            evidence=told["evidence"],
            check=how,
        )
    except ValueError as problem:
        raise ContractError(
            "unreadable_rubric", f"{path}, line {number}: {_said(problem)}"
        ) from problem


def _several(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split("|") if part.strip())


def _said(problem: ValueError) -> str:
    if isinstance(problem, ValidationError):
        return "; ".join(str(error["msg"]) for error in problem.errors())
    return str(problem)


def read_cases(
    folder: Path, spec: TaskSpec, author: str, drafted_by: str | None = None
) -> list[Case]:
    cases = []
    for place in sorted(path for path in folder.iterdir() if path.is_dir()):
        inputs: dict[str, JsonValue] = {}
        for field in spec.inputs:
            path = place / f"{field.name}.txt"
            if path.is_file():
                inputs[field.name] = path.read_text(encoding="utf-8").strip()
            elif field.required:
                raise ContractError("incomplete_case", f"{place} has no {path.name}")
        same = place / "family.txt"
        cases.append(
            Case(
                case_id=place.name,
                family=same.read_text(encoding="utf-8").strip() if same.is_file() else place.name,
                inputs=inputs,
                initial_state={},
                expected_state={},
                rubric=read_rubric(place / RUBRIC, author, drafted_by),
            )
        )
    require_asked(spec, [case.rubric for case in cases])
    if not cases:
        raise ContractError("no_cases", f"{folder} has no folder with a task")
    return cases


def by_author(spec: TaskSpec, cases: Sequence[Case]) -> list[Worked]:
    """The author's own answers, for supervised training, with the criteria as the note."""
    found = []
    for case in cases:
        rubric = case.rubric
        if rubric is None:
            raise ContractError("no_rubric", case.case_id)
        done = Finish(message=rubric.reference)
        receipt = run_attempt(spec, NoSystems(), case, partial(_say, done)).receipt
        points = "\n".join(
            f"- {'Must: ' if c.kind is Kind.MUST else '' if c.wanted else 'Avoid: '}{c.text}"
            for c in rubric.criteria
        )
        note = f"Reviewer's note on this task, not to be mentioned in the answer:\n{points}"
        found.append(Worked(case, receipt, note))
    return found


def _say(done: Finish, view: View) -> Finish:
    return done


def text_workflow(
    spec: TaskSpec,
    grader: RubricGrader,
    reward: RubricGrader,
    duplicate_on: tuple[str, ...],
    practice: Sequence[Case] = (),
    reply_tokens: int = 2048,
    prompt_tokens: int = 32_768,
    group_of: Callable[[Case], str] | None = None,
    teacher_advice: str = "",
) -> Workflow:
    """A workflow without systems behind it. grader judges tests, reward judges practice."""
    if spec.tools:
        raise ContractError("not_only_text", "this work has tools, so it needs a simulator")

    def describe(inputs: object, before: State, after: State) -> tuple[str, tuple[str, ...]]:
        return "live", ()

    return Workflow(
        spec=spec,
        simulator=NoSystems(),
        grader=grader,
        reward=reward,
        duplicate_on=duplicate_on,
        describe=describe,
        withhold=lambda inputs, before, steps: {},
        group_of=group_of or (lambda case: case.family),
        teacher_advice=teacher_advice,
        practice=lambda count: by_author(spec, practice[:count]),
        reply_tokens=reply_tokens,
        prompt_tokens=prompt_tokens,
    )
