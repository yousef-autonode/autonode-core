"""How a workflow is described. New workflows add a definition, not engine code."""

from enum import StrEnum
from typing import Any, Self

from pydantic import Field, JsonValue, model_validator

from autonode_core.contracts.base import Contract, Identifier, Name
from autonode_core.contracts.records import Task
from autonode_core.errors import ContractError


class FieldType(StrEnum):
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    OBJECT = "object"
    ARRAY = "array"


_PYTHON_TYPES: dict[FieldType, tuple[type, ...]] = {
    FieldType.STRING: (str,),
    FieldType.INTEGER: (int,),
    FieldType.NUMBER: (int, float),
    FieldType.BOOLEAN: (bool,),
    FieldType.OBJECT: (dict,),
    FieldType.ARRAY: (list,),
}


class FieldSpec(Contract):
    name: Name
    type: FieldType
    description: str = Field(min_length=1)
    required: bool = True
    choices: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def _choices_are_strings(self) -> Self:
        if self.choices is not None and self.type is not FieldType.STRING:
            raise ValueError("choices are only supported on string fields")
        return self

    def problem_with(self, value: JsonValue) -> str | None:
        ok = isinstance(value, _PYTHON_TYPES[self.type])
        if isinstance(value, bool) and self.type is not FieldType.BOOLEAN:
            ok = False
        if not ok:
            return f"{self.name} must be {self.type}"
        if self.choices is not None and value not in self.choices:
            return f"{self.name} must be one of {', '.join(self.choices)}"
        return None


def _check_values(
    specs: tuple[FieldSpec, ...], values: dict[str, JsonValue], code: str, where: str
) -> None:
    known = {spec.name: spec for spec in specs}
    problems = [f"{name} is not declared" for name in values if name not in known]
    for name, spec in known.items():
        if name in values:
            problem = spec.problem_with(values[name])
            if problem:
                problems.append(problem)
        elif spec.required:
            problems.append(f"{name} is missing")
    if problems:
        raise ContractError(code, f"{where}: {'; '.join(problems)}")


def _unique(names: list[str], what: str) -> None:
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"repeated {what}: {', '.join(repeated)}")


class ToolSpec(Contract):
    name: Name
    description: str = Field(min_length=1)
    parameters: tuple[FieldSpec, ...] = ()

    @model_validator(mode="after")
    def _unique_parameters(self) -> Self:
        _unique([p.name for p in self.parameters], "parameters")
        return self


class TaskSpec(Contract):
    """A workflow definition.

    private_fields, outcome_source and grader_ref describe evidence the model must never see.
    public_view() is built from an allowlist, so adding a field here does not expose it.
    """

    scope_id: Identifier
    task_family: Name
    version: int = Field(ge=1)
    instructions: str = Field(min_length=1)
    inputs: tuple[FieldSpec, ...] = Field(min_length=1)
    tools: tuple[ToolSpec, ...] = ()
    private_fields: tuple[FieldSpec, ...] = ()
    decision_point: str = Field(min_length=1)
    outcome_source: Identifier
    outcome_due_seconds: int = Field(gt=0)
    success_metric: str = Field(min_length=1)
    grader_ref: Identifier

    @model_validator(mode="after")
    def _names_do_not_collide(self) -> Self:
        _unique([t.name for t in self.tools], "tools")
        _unique([f.name for f in (*self.inputs, *self.private_fields)], "fields")
        return self

    def public_view(self) -> dict[str, Any]:
        return {
            "task_family": self.task_family,
            "version": self.version,
            "instructions": self.instructions,
            "inputs": [f.model_dump(mode="json") for f in self.inputs],
            "tools": [t.model_dump(mode="json") for t in self.tools],
        }

    def check_task(self, task: Task) -> None:
        expected = (self.scope_id, self.task_family, self.version)
        if (task.scope_id, task.task_family, task.spec_version) != expected:
            raise ContractError("spec_mismatch", f"task {task.record_id} uses another definition")
        _check_values(self.inputs, task.inputs, "invalid_inputs", "inputs")

    def check_action(self, tool_name: str, arguments: dict[str, JsonValue]) -> None:
        for tool in self.tools:
            if tool.name == tool_name:
                _check_values(tool.parameters, arguments, "invalid_action", tool_name)
                return
        raise ContractError("tool_not_allowed", tool_name)
