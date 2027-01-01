"""Looks for the causes of a failure by trying the same case again with one thing changed.

A change counts only if the case then succeeds more often than chance explains, compared with
unchanged attempts made beside it. A failure keeps every cause that was shown, and stays unexplained
if none was.
"""

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum

from pydantic import Field

from autonode_core.contracts.base import Contract, Identifier


class Suspect(StrEnum):
    """What helped, and so what may have been wrong."""

    LOOK_UP = "look_up"  # it was given the right records
    ARITHMETIC = "arithmetic"  # it was given the right calculation
    NO_ANSWER = "no_answer"  # every tool answered at once
    TOOL = "tool"  # the tools gave checked replies
    INSTRUCTION = "instruction"  # the instructions were clearer
    SKILL = "skill"  # it saw how an expert did a similar case
    MODEL_SIZE = "model_size"  # a stronger model did it
    # Somebody else marked the same answers otherwise. Which of the two is right, a person says.
    GRADER = "markers_disagree"


# Not the model's doing. Training on such cases would teach it something wrong.
OUTSIDE = frozenset({Suspect.TOOL, Suspect.GRADER})
# These change who does the work or who marks it, so they say nothing when put together with others.
_ALONE = frozenset({Suspect.MODEL_SIZE, Suspect.GRADER})


class CausePolicy(Contract):
    # The most failures to look into at a time, and the attempts at each for every change.
    failures: int = Field(default=20, ge=1)
    tries: int = Field(default=8, ge=5)
    # How often a change that does nothing may be suspected in a case, over all changes together.
    chance: float = Field(default=0.05, gt=0, lt=0.5)


class Evidence(Contract):
    """Attempts at one case with these things changed."""

    changed: tuple[Suspect, ...]
    solved: int = Field(ge=0)
    tried: int = Field(ge=1)
    # How likely so many more successes than without the change would be if it did nothing.
    chance: float


class Finding(Contract):
    case_id: Identifier
    # The same case again with nothing changed.
    solved: int = Field(ge=0)
    tried: int = Field(ge=1)
    # It succeeds as often as not, so this failure needs no other cause. More practice may help.
    unsteady: bool = False
    # Each of these is enough by itself.
    suspects: tuple[Suspect, ...] = ()
    # None of these is enough, and without any one of them the case fails.
    together: tuple[Suspect, ...] = ()
    evidence: tuple[Evidence, ...] = ()

    @property
    def explained(self) -> bool:
        return bool(self.unsteady or self.suspects or self.together)

    @property
    def beyond_a_stronger_model(self) -> bool:
        return any(
            one.changed == (Suspect.MODEL_SIZE,) and 2 * one.solved < one.tried
            for one in self.evidence
        )


# Tries these cases so many times with these things changed, and says which attempts were right.
# Cases for which nobody has what it takes, such as a calculation, are left out.
Retry = Callable[[Sequence[str], tuple[Suspect, ...], int], Mapping[str, Sequence[bool]]]


def find_causes(
    cases: Sequence[str],
    available: Sequence[Suspect],
    retry: Retry,
    policy: CausePolicy | None = None,
) -> list[Finding]:
    policy = policy or CausePolicy()
    chosen = list(cases)[: policy.failures]
    if not chosen:
        return []
    control = {name: list(won) for name, won in retry(chosen, (), policy.tries).items()}
    chosen = [name for name in chosen if control.get(name)]
    steady = [name for name in chosen if 2 * sum(control[name]) < len(control[name])]

    def against(changed: tuple[Suspect, ...], names: Sequence[str]) -> dict[str, Evidence]:
        found = retry(names, changed, policy.tries) if names else {}
        return {
            name: Evidence(
                changed=changed,
                solved=sum(won),
                tried=len(won),
                chance=more_often(sum(won), len(won), sum(control[name]), len(control[name])),
            )
            for name, won in found.items()
            if won
        }

    single = {suspect: against((suspect,), steady) for suspect in dict.fromkeys(available)}
    findings = {}
    for name in chosen:
        seen = [found[name] for found in single.values() if name in found]
        limit = policy.chance / max(len(seen), 1)
        findings[name] = Finding(
            case_id=name,
            solved=sum(control[name]),
            tried=len(control[name]),
            unsteady=name not in steady,
            suspects=tuple(one.changed[0] for one in seen if one.chance <= limit),
            evidence=tuple(seen),
        )
    _try_together(findings, single, against, policy)
    return [findings[name] for name in chosen]


def _try_together(
    findings: dict[str, Finding],
    single: Mapping[Suspect, Mapping[str, Evidence]],
    against: Callable[[tuple[Suspect, ...], Sequence[str]], dict[str, Evidence]],
    policy: CausePolicy,
) -> None:
    """Two things can be wrong at once. Then no single change helps. So everything is changed, and
    then each thing is taken away again."""
    groups: dict[tuple[Suspect, ...], list[str]] = {}
    for name, finding in findings.items():
        had = tuple(s for s, found in single.items() if s not in _ALONE and name in found)
        # That a stronger model can do it does not say what this one lacks.
        known = finding.unsteady or set(finding.suspects) - {Suspect.MODEL_SIZE}
        if not known and len(had) > 1:
            groups.setdefault(had, []).append(name)
    for everything, names in groups.items():
        whole = against(everything, names)
        helped = [name for name in names if name in whole and whole[name].chance <= policy.chance]
        without = {
            left: against(tuple(s for s in everything if s is not left), helped)
            for left in everything
        }
        for name in names:
            seen = [whole[name]] if name in whole else []
            needed = []
            for left, found in without.items():
                if name not in found or name not in helped:
                    continue
                seen.append(found[name])
                # Here the question is the other way round: does it get worse?
                all_of_it, rest = whole[name], found[name]
                worse = more_often(all_of_it.solved, all_of_it.tried, rest.solved, rest.tried)
                if worse <= policy.chance / len(everything):
                    needed.append(left)
            finding = findings[name]
            findings[name] = finding.model_copy(
                update={
                    "together": tuple(needed) if len(needed) > 1 else (),
                    "evidence": (*finding.evidence, *seen),
                }
            )


def more_often(solved: int, tried: int, control_solved: int, control_tried: int) -> float:
    """Fisher's exact test, one-sided: the chance of at least this many of the successes falling to
    the changed attempts if the change made no difference."""
    total, right = tried + control_tried, solved + control_solved
    ways = math.comb(total, right)
    most = min(tried, right)
    return min(
        1.0,
        sum(
            math.comb(tried, k) * math.comb(control_tried, right - k)
            for k in range(solved, most + 1)
        )
        / ways,
    )


class Summary(Contract):
    """Findings on many failures, counted. One failure can count under several causes."""

    failures: int
    unsteady: int
    unexplained: int
    # Failures in which each was enough by itself, and those that needed several things at once.
    suspects: dict[Suspect, int]
    together: dict[str, int]
    # The share of attempts that were right with one thing changed, over the same cases, and the
    # share without.
    rates: dict[Suspect, tuple[float, float]]


def summarize(findings: Sequence[Finding]) -> Summary:
    counted = Counter(suspect for one in findings for suspect in one.suspects)
    joint = Counter(" and ".join(one.together) for one in findings if one.together)
    rates = {}
    for suspect in Suspect:
        pairs = [(one, e) for one in findings for e in one.evidence if e.changed == (suspect,)]
        if pairs:
            rates[suspect] = (
                sum(e.solved for _, e in pairs) / sum(e.tried for _, e in pairs),
                sum(one.solved for one, _ in pairs) / sum(one.tried for one, _ in pairs),
            )
    return Summary(
        failures=len(findings),
        unsteady=sum(one.unsteady for one in findings),
        unexplained=sum(not one.explained for one in findings),
        suspects=dict(counted),
        together=dict(joint),
        rates=rates,
    )
