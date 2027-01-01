"""What a model is given when a failed case is tried again with one thing changed."""

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from autonode_core.data.dataset import near_key
from autonode_core.environments import Case, Receipt, ToolFailure, ToolStatus
from autonode_core.evaluation import CaseScore, grade_all
from autonode_core.loop.platform import Asked, opening
from autonode_core.loop.workflow import Worked, Workflow
from autonode_core.models import Decoding
from autonode_core.selection import Repair, Suspect

TEMPERATURE = 0.7


@dataclass(frozen=True)
class Retries:
    """Turns a change into attempts at the cases that it can be made for."""

    work: str
    workflow: Workflow
    model: str
    failed: Mapping[str, Worked]
    # Other worked requests, to show one of.
    examples: Sequence[Worked]
    repair: Repair | None
    # None if there is no stronger model, or if it may not see the work.
    stronger: str | None
    ask: Callable[[Asked], list[Receipt]]

    def available(self) -> tuple[Suspect, ...]:
        """In the order in which they are tried."""
        workflow = self.workflow
        offered = {
            Suspect.LOOK_UP: bool(workflow.spec.tools),
            Suspect.ARITHMETIC: workflow.calculation is not None,
            Suspect.NO_ANSWER: any(one.case.faults for one in self.failed.values()),
            Suspect.TOOL: workflow.checked is not None,
            Suspect.INSTRUCTION: self.repair is not None,
            Suspect.SKILL: bool(self.examples),
            Suspect.MODEL_SIZE: self.stronger is not None,
            Suspect.GRADER: True,
        }
        return tuple(suspect for suspect, there in offered.items() if there)

    def __call__(
        self, names: Sequence[str], changed: tuple[Suspect, ...], tries: int
    ) -> dict[str, list[bool]]:
        cases, notes = [], {}
        for name in names:
            given = self._given(self.failed[name], changed)
            if given is not None:
                case, note = given
                cases.append(case)
                notes[opening(case)] = note
        if not cases:
            return {}
        # Other chances for each change, so that one lucky seed does not help them all.
        first = 1000 * sum(1 << list(Suspect).index(suspect) for suspect in changed)
        by = [c for c in changed if c not in (Suspect.MODEL_SIZE, Suspect.GRADER)]
        asked = Asked(
            work=self.work,
            model=self.stronger or "" if Suspect.MODEL_SIZE in changed else self.model,
            decodings=tuple(
                Decoding(
                    temperature=TEMPERATURE,
                    seed=first + number,
                    max_tokens=self.workflow.reply_tokens,
                )
                for number in range(1, tries + 1)
            ),
            each=True,
            cases=tuple(cases),
            notes=notes if any(notes.values()) else None,
            repair=self.repair if Suspect.INSTRUCTION in by else None,
            instructions=self.workflow.teacher_advice if Suspect.MODEL_SIZE in changed else "",
            checked=Suspect.TOOL in by,
        )
        grader = self.workflow.grader
        if Suspect.GRADER in changed:
            # The very same attempts as without any change, marked by somebody else.
            grader = self.workflow.second_marker or self.workflow.reward
            asked = asked.model_copy(update={"decodings": _plain(asked.decodings, first)})
        won: dict[str, list[bool]] = {}
        for score in grade_all(grader, self.ask(asked)):
            won.setdefault(score.case_id, []).append(_good(score))
        return won

    def _given(self, one: Worked, changed: tuple[Suspect, ...]) -> tuple[Case, str] | None:
        case, notes = one.case, []
        for suspect in changed:
            note: str | None = ""
            match suspect:
                case Suspect.LOOK_UP:
                    note = records_of(self.workflow, one)
                case Suspect.ARITHMETIC:
                    note = self.workflow.calculation(one) if self.workflow.calculation else None
                case Suspect.SKILL:
                    note = example_for(self.workflow, one, self.examples)
                case Suspect.NO_ANSWER if not case.faults:
                    note = None
                case Suspect.NO_ANSWER:
                    case = case.model_copy(update={"faults": {}})
            if note is None:
                return None
            notes.append(note)
        return case, "\n\n".join(note for note in notes if note)


def _plain(decodings: Sequence[Decoding], first: int) -> tuple[Decoding, ...]:
    return tuple(one.model_copy(update={"seed": one.seed - first}) for one in decodings)


def _good(score: CaseScore) -> bool:
    return score.success and not score.errors


def records_of(workflow: Workflow, one: Worked) -> str | None:
    """What the expert looked up, without what they made of it. None if they looked nothing up."""
    state, lines = copy.deepcopy(one.case.initial_state), []
    for step in one.answer.steps:
        before = copy.deepcopy(state)
        try:
            workflow.simulator.call(state, step.action.tool, copy.deepcopy(step.action.arguments))
        except ToolFailure:
            continue
        if state == before and step.result.status is ToolStatus.OK:
            lines.append(
                f"{step.action.tool}({_json(step.action.arguments)}) gives "
                f"{_json(step.result.result)}"
            )
        elif state != before:
            # Anything read later already shows what the expert did.
            break
    if not lines:
        return None
    return "These are the records that matter for this request:\n" + "\n".join(lines)


def example_for(workflow: Workflow, one: Worked, examples: Sequence[Worked]) -> str | None:
    """The most similar request of the same kind that an expert worked on, and what they did."""
    kinds, group = set(one.case.slices), workflow.group_of(one.case)
    words = set(near_key(" ".join(workflow.request_of(one.case))).split())

    def nearness(other: Worked) -> tuple[int, float, str]:
        its = set(near_key(" ".join(workflow.request_of(other.case))).split())
        shared = len(words & its) / max(len(words | its), 1)
        return len(kinds & set(other.case.slices)), shared, other.case.case_id

    others = [
        other
        for other in examples
        if other.case.case_id != one.case.case_id and other.case.family != one.case.family
    ]
    # The same sentence about somebody else would give the answer away.
    others = [o for o in others if workflow.group_of(o.case) != group] or others
    if not others:
        return None
    best = max(others, key=nearness)
    steps = [
        f"{step.action.text} {step.action.tool}({_json(step.action.arguments)}) gives "
        f"{_json(step.result.model_dump(mode='json', exclude_none=True))}".strip()
        for step in best.answer.steps
    ]
    return (
        "This is how an expert handled another request. Its details do not apply here.\n"
        f"Request: {_json(dict(best.case.inputs))}\n"
        + "\n".join(steps)
        + f"\nReply: {best.answer.final_message or ''}"
    )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
