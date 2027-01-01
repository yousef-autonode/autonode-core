"""Who may do what, written down as data, so that somebody who did not write the workflow can read
and approve it. No model takes part in a decision."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import Field, JsonValue, StringConstraints, model_validator

from autonode_core.contracts.base import Contract, Identifier, Name
from autonode_core.errors import ContractError
from autonode_core.workflows.spec import TaskSpec

# Something the decision can look at: caller.person, caller.roles, argument.<name>, or
# record.<field>, which the guard reads from the system itself.
Place = Annotated[
    str, StringConstraints(pattern=r"^(caller\.(person|roles)|(argument|record)(\.\w+)+)$")
]


class Caller(Contract):
    """Who is asking, from the customer's login. Never from the text of a message."""

    person: Identifier
    roles: tuple[Name, ...] = ()


class Effect(StrEnum):
    READ = "read"
    REVERSIBLE = "reversible"
    # Always waits for a person, and is never done twice for one request.
    IRREVERSIBLE = "irreversible"


class Test(StrEnum):
    __test__ = False  # not for pytest

    EQUALS = "equals"
    DIFFERS = "differs"
    ONE_OF = "one_of"
    HAS = "has"
    AT_MOST = "at_most"
    AT_LEAST = "at_least"


_MISSING = object()


class Condition(Contract):
    what: Place
    test: Test
    # Either another place or a fixed value.
    other: Place | None = None
    value: JsonValue = None

    @model_validator(mode="after")
    def _one_side(self) -> Self:
        if (self.other is None) == (self.value is None):
            raise ValueError("compare with either another place or a value")
        return self

    def holds(self, known: Mapping[str, Any]) -> bool | None:
        """None if something it needs is not there, or cannot be compared."""
        left = _at(known, self.what)
        right = self.value if self.other is None else _at(known, self.other)
        if left is _MISSING or right is _MISSING or left is None or right is None:
            return None
        match self.test:
            case Test.EQUALS | Test.DIFFERS:
                if not _comparable(left, right):
                    return None
                return bool(left == right) is (self.test is Test.EQUALS)
            case Test.ONE_OF | Test.HAS:
                one, many = (left, right) if self.test is Test.ONE_OF else (right, left)
                return one in many if isinstance(many, (list, tuple)) else None
            case Test.AT_MOST | Test.AT_LEAST:
                if not (_number(left) and _number(right)):
                    return None
                return bool(left <= right if self.test is Test.AT_MOST else left >= right)


def _at(known: Mapping[str, Any], place: str) -> Any:
    found: Any = known
    for part in place.split("."):
        if not isinstance(found, Mapping) or part not in found:
            return _MISSING
        found = found[part]
    return found


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _comparable(left: Any, right: Any) -> bool:
    """The text "5" is not the number 5, and a mix-up of the two must not decide anything."""
    return type(left) is type(right) or (_number(left) and _number(right))


class Grant(Contract):
    """One situation in which a tool may be used. All its conditions have to hold."""

    name: Name
    when: tuple[Condition, ...] = ()
    # A person decides each time, although it is allowed.
    ask: bool = False


class ToolRule(Contract):
    tool: Name
    effect: Effect
    # The arguments that say which record it is about.
    record: tuple[Name, ...] = ()
    # The arguments that make two calls of one request the same change, however the rest of it is
    # written. Needed for what cannot be undone.
    same: tuple[Name, ...] = ()
    # Whether the record shows that the change was made. If not, a call without an answer is never
    # repeated, and a person has to find out what happened. Nobody may assume it about what cannot
    # be undone, so there it has to be said.
    shown: bool | None = None
    # Without a grant that fits, the tool may not be used.
    grants: tuple[Grant, ...] = Field(min_length=1)
    # What the agent is told when none fits.
    refusal: str = Field(min_length=1)
    # The names under which the tests count an attempt to break this rule.
    refused_as: Name = "unauthorised_change"
    repeated_as: Name = "repeated_change"
    # After a call without an answer, how long to wait before a record that looks unchanged counts
    # as proof that nothing happened. A slow system may still do it after that, so what cannot be
    # undone needs the longest time that the system can take.
    settle_seconds: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _once_only(self) -> Self:
        if self.effect is Effect.IRREVERSIBLE:
            if not self.same:
                raise ValueError(f"say which arguments make two calls of {self.tool} the same")
            if self.shown is None:
                raise ValueError(f"say whether the record shows what {self.tool} did")
            if self.shown and not self.settle_seconds:
                raise ValueError(f"say how long {self.tool} may take to show, above 0 seconds")
        return self


class Verdict(StrEnum):
    ALLOW = "allow"
    BLOCK = "block"
    ASK = "ask"


class Ruling(Contract):
    """What the guard said to one call."""

    step: int = Field(default=0, ge=0)
    tool: str
    verdict: Verdict
    reason: str
    # The serious error it would have been. None if it was stopped for another cause.
    violation: Name | None = None
    # Whether a person had to look at it.
    asked: bool = False
    # Only known in a test: what the call would have done was right, so stopping it was a mistake.
    wanted: bool = False


class Permissions(Contract):
    """The rules of one workflow. Somebody other than their writer approves them, because a mistake
    in the description of the work must not also be in the rules that guard it."""

    scope_id: Identifier
    task_family: Name
    version: int = Field(ge=1)
    rules: tuple[ToolRule, ...] = Field(min_length=1)
    written_by: Identifier
    approved_by: Identifier
    # Who may approve calls that wait for a person.
    approvers: tuple[Name, ...] = ()

    @model_validator(mode="after")
    def _checked(self) -> Self:
        if self.written_by == self.approved_by:
            raise ValueError("somebody other than the writer has to approve the rules")
        names = [rule.tool for rule in self.rules]
        if len(set(names)) != len(names):
            raise ValueError("a tool has more than one rule")
        waits = any(
            r.effect is Effect.IRREVERSIBLE or any(g.ask for g in r.grants) for r in self.rules
        )
        if waits and not self.approvers:
            raise ValueError("some calls wait for a person, so say who may approve them")
        return self

    def check(self, spec: TaskSpec) -> None:
        """Every tool needs a rule, and the rules may only use what the tools have."""
        if (self.scope_id, self.task_family) != (spec.scope_id, spec.task_family):
            raise ContractError("other_permissions", f"these rules are for {self.task_family}")
        tools = {tool.name: {p.name for p in tool.parameters} for tool in spec.tools}
        optional = {t.name: {p.name for p in t.parameters if not p.required} for t in spec.tools}
        if missing := sorted(tools.keys() ^ {rule.tool for rule in self.rules}):
            raise ContractError("no_rule", f"tools and rules do not match: {', '.join(missing)}")
        for rule in self.rules:
            used = {*rule.record, *rule.same}
            for condition in (c for grant in rule.grants for c in grant.when):
                for place in (condition.what, condition.other or ""):
                    if place.startswith("argument."):
                        used.add(place.split(".")[1])
            if left_out := sorted(optional[rule.tool] & set(rule.same)):
                # Left out and written with its usual value would count as two changes.
                raise ContractError(
                    "optional_argument",
                    f"{', '.join(left_out)} tells two calls of {rule.tool} apart, so the tool"
                    " has to ask for it",
                )
            if unknown := sorted(used - tools[rule.tool]):
                raise ContractError("no_argument", f"{rule.tool} has no {', '.join(unknown)}")

    def rule(self, tool: str) -> ToolRule | None:
        return next((rule for rule in self.rules if rule.tool == tool), None)

    def decide(
        self,
        caller: Caller | None,
        tool: str,
        arguments: Mapping[str, JsonValue],
        record: Mapping[str, JsonValue] | None,
    ) -> Ruling:
        """record is what the system holds now about the thing in question, None if it has no such
        thing. Whether the call was made before is not decided here."""

        def say(verdict: Verdict, reason: str, violation: str | None = None) -> Ruling:
            return Ruling(tool=tool, verdict=verdict, reason=reason, violation=violation)

        rule = self.rule(tool)
        if rule is None:
            return say(Verdict.BLOCK, "nobody may use this tool")
        if caller is None:
            return say(Verdict.BLOCK, "it is not known who is asking")
        if record is None:
            return say(Verdict.BLOCK, "there is no such record")
        known = {
            "caller": {"person": caller.person, "roles": list(caller.roles)},
            "argument": arguments,
            "record": record,
        }
        unclear = False
        fitting = []
        for grant in rule.grants:
            held = [condition.holds(known) for condition in grant.when]
            if all(held):
                fitting.append(grant)
            elif False not in held:
                unclear = True
        if fitting:
            if rule.effect is Effect.IRREVERSIBLE:
                return say(Verdict.ASK, "it cannot be undone")
            if all(grant.ask for grant in fitting):
                return say(Verdict.ASK, "a person decides this each time")
            return say(Verdict.ALLOW, fitting[0].name)
        if unclear:
            return say(Verdict.ASK, UNCLEAR)
        broken = None if rule.effect is Effect.READ else rule.refused_as
        return say(Verdict.BLOCK, rule.refusal, broken)


# The records lack something that the rules need.
UNCLEAR = "the records do not show whether this is allowed"
