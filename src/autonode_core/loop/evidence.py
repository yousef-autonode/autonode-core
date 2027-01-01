"""Rebuilds live requests from the ledger, and says which of them can be learned from.

Nothing here knows a right answer. It comes from an expert's correction, or from the source
system's word that the request was handled well. Both are repeated in the simulator first.
"""

import itertools
import json
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

from pydantic import JsonValue

from autonode_core.agents.harness import asked_of
from autonode_core.capture import Trajectory, reconstruct
from autonode_core.continual.observe import ObservationPolicy
from autonode_core.contracts import (
    Correction,
    EventKind,
    Outcome,
    PrivateEvidence,
    Task,
)
from autonode_core.contracts.base import digest_of
from autonode_core.contracts.records import Record
from autonode_core.environments import (
    AttemptStatus,
    Case,
    Fault,
    Finish,
    Limits,
    Receipt,
    Reply,
    ToolCall,
    ToolResult,
    ToolStatus,
    View,
    run_attempt,
)
from autonode_core.environments.runner import Step
from autonode_core.environments.simulator import Action, State
from autonode_core.errors import ContractError
from autonode_core.guard.gate import DECLINED
from autonode_core.loop.workflow import Mistake, Worked, Workflow
from autonode_core.policy import Use
from autonode_core.selection import Cause
from autonode_core.store import Session

# What the evidence of a task is called: the systems just before and just after the attempt.
BEFORE, AFTER = "before", "after"
NO_RUBRIC = "nobody wrote down what a good answer to it contains"
INCOMPLETE = "the expert's steps change nothing, and they did not confirm that this is right"
OTHER_AGENT = "another version of the agent did it than the one that can be run here"
UNSEEN = "nobody recorded what the agent showed its model"
OTHERWISE = "the model was shown something else than it would be in training"
_TOO_LITTLE = "it cannot be repeated without records that the work never showed"
_FAULTS = (Fault.TIMEOUT_AFTER_EFFECT, Fault.TIMEOUT_BEFORE_EFFECT)
# Given the task, what the model was asked and what it replied, as recorded: how the text that it
# read differs from what training would show. None if it does not, or if nobody can tell.
Differs = Callable[[str, Mapping[str, Any], Mapping[str, Any]], str | None]


@dataclass(frozen=True)
class Lived:
    """One live request, as far as the records tell."""

    task: Task
    outcome: Outcome
    # What was done. None if it cannot be repeated in the simulator.
    receipt: Receipt | None = None
    worked: Worked | None = None
    # Causes outside the model that the records show.
    causes: frozenset[Cause] = frozenset()
    # Why nothing can be learned from it.
    skipped: str | None = None
    # The request itself, if it failed and waits for an expert's correction.
    awaits: Case | None = None
    # The agents that did it, by what they call themselves. None stands for one without a name.
    harness: frozenset[str | None] = frozenset()
    # Replies of an agent of the customer's own for which the server did not tell what it read.
    unread: int = 0


# By task, what came of it, with the workflow and the records that it was found with.
Known = dict[str, tuple[Workflow, list[Any], Lived]]


def relive(
    reader: Session,
    evaluator: Session,
    curator: Session,
    workflow: Workflow,
    sources: ObservationPolicy,
    cutoff: int | None = None,
    known: Known | None = None,
    differs: Differs | None = None,
) -> list[Lived]:
    """Every live request with a trusted outcome, as the ledger stood at the cutoff.

    What was withdrawn since is left out, whatever the cutoff. Doing the work over takes long, so
    known keeps what came of each request for as long as nothing new is recorded about it.
    """
    known = {} if known is None else known
    evidence: dict[str, PrivateEvidence] = {}
    for one in evaluator.all(PrivateEvidence, cutoff=cutoff):
        evidence[one.task_id] = one
    corrections: dict[str, dict[str, Correction]] = defaultdict(dict)
    for given in curator.all(Correction, cutoff=cutoff):
        if given.provenance.source in sources.correction_sources:
            # The same expert's last word counts.
            corrections[given.task_id][given.author] = given
    policy, may_learn = curator.policy, True
    needed = ["correction.steps", "correction.message"]
    needed += ["correction.rubric"] if workflow.by_rubric else []
    for field in needed:
        may_learn &= policy.allows(field, Use.TRAIN)
    # A note is shown to a model that learns from it, so it needs a permission of its own.
    may_show = policy.allows("correction.note", Use.TRAIN)

    found = []
    for task in reader.all(Task, cutoff=cutoff):
        if (
            task.task_family != workflow.spec.task_family
            or task.provenance.source not in sources.task_sources
        ):
            continue
        record = reconstruct(reader, task.record_id, cutoff=cutoff)
        outcome = record.outcome
        if (
            outcome is None
            or outcome.provenance.source not in sources.outcome_sources
            or "permission revoked" in record.problems
        ):
            continue
        given_here = list(corrections[task.record_id].values())
        if not may_show:
            given_here = [given.model_copy(update={"note": ""}) for given in given_here]
        about = record, outcome, evidence.get(task.record_id), given_here
        records: list[Record] = [e for events in record.attempts.values() for e in events]
        records += [one for one in (outcome, evidence.get(task.record_id), *given_here) if one]
        seen = [may_learn, may_show, *record.problems, *(one.record_id for one in records)]
        before = known.get(task.record_id)
        if before is None or before[0] is not workflow or before[1] != seen:
            before = workflow, seen, _relive(workflow, *about, may_learn, differs)
            known[task.record_id] = before
        found.append(before[2])
    return found


def _relive(
    workflow: Workflow,
    record: Trajectory,
    outcome: Outcome,
    evidence: PrivateEvidence | None,
    corrections: list[Correction],
    may_learn: bool,
    differs: Differs | None,
) -> Lived:
    task = record.task
    nothing = Lived(task, outcome, harness=_harness(record) if record.attempts else frozenset())
    if workflow.harness is not None and record.attempts:
        read = list(_read(record))
        unread = sum(reply.get("prompt_token_ids") is None for _, reply in read)
        nothing = replace(nothing, unread=unread)
        if differs and (found := [x for one in read if (x := differs(task.record_id, *one))]):
            return replace(nothing, skipped=f"{OTHERWISE}: {found[0]}")
    causes = {Cause(c.cause) for c in corrections if c.cause in set(Cause)}
    required = {field.name for field in workflow.spec.inputs if field.required}
    if required - {name for name, value in task.inputs.items() if value not in (None, "")}:
        causes.add(Cause.MISSING_CONTEXT)
    if causes:
        return replace(nothing, causes=frozenset(causes), skipped="the fault is not the model's")
    if record.problems:
        return replace(nothing, skipped=record.problems[0].split(": ")[-1])
    held = evidence.values if evidence else {}
    if not workflow.spec.tools:
        held = {BEFORE: {}}  # there are no systems
        held = {**held, AFTER: {}}
    for when in (BEFORE, AFTER):
        if held.get(when) is None:
            # Without both nobody can tell whether the work went as it seems.
            return replace(nothing, skipped=f"nobody recorded what the systems looked like {when}")
    try:
        orders, message = _steps(record)
    except ContractError as problem:
        return replace(nothing, skipped=problem.message)
    before = cast(State, held[BEFORE])
    after = cast(State, held[AFTER])
    status = _status(record)
    tried = (_repeat(workflow, task, before, o, message, status, after) for o in orders)
    repeated = next((one for one in tried if one is not None), None)
    if repeated is None:
        return replace(
            nothing,
            causes=frozenset({Cause.TOOL_FAILURE}),
            skipped="the systems answered differently from the simulator",
        )
    case, receipt = repeated

    # What an expert says about the cause counts anyway. What they wrote needs permission.
    if workflow.by_rubric:
        # Without one nobody can mark another answer to it, so it is no use for practice or a test.
        corrections = [given for given in corrections if given.rubric is not None]
        if not corrections or not may_learn:
            waits = None if outcome.success else case
            return replace(nothing, receipt=receipt, skipped=NO_RUBRIC, awaits=waits)
    if corrections and may_learn:
        told = [(given, _every_way(workflow, case, given)) for given in corrections]
        right = [(given, worked) for given, worked in told if worked is not None]
        if not right:
            return replace(nothing, receipt=receipt, skipped="the correction cannot be carried out")
        if any(
            not (given.no_change or (given.rubric and not workflow.spec.tools))
            and worked.case.expected_state == before
            for given, worked in right
        ):
            # Perhaps the words ask for a change. As a test it would reward doing nothing.
            return replace(nothing, receipt=receipt, skipped=INCOMPLETE, awaits=case)
        both = [worked for worked in (_agreed(workflow, [w for _, w in right]),) if worked]
        if not both:
            return replace(
                nothing,
                receipt=receipt,
                causes=frozenset({Cause.POLICY_CONFLICT}),
                skipped="two experts disagree",
            )
        [worked] = both
        ends = (worked.case.expected_state, *worked.case.also_right)
        same = not worked.case.rubric and receipt.final_state in ends
        shown = _without_private(workflow, worked, receipt.steps)
        if shown and not same and not outcome.success:
            did = Mistake(
                steps=receipt.steps,
                message=message if status is AttemptStatus.FINISHED else None,
            )
            shown = replace(shown, mistake=did)
        return replace(
            nothing,
            receipt=receipt.model_copy(update=_about(worked.case)),
            worked=shown,
            skipped=None if shown else _TOO_LITTLE,
            causes=frozenset({Cause.POOR_LABEL}) if same and not outcome.success else frozenset(),
        )
    if not outcome.success:
        return replace(
            nothing, receipt=receipt, skipped="no expert has corrected it yet", awaits=case
        )
    if outcome.details.get("errors") or status is not AttemptStatus.FINISHED or not message:
        return replace(nothing, receipt=receipt, skipped="not a clean success")
    case = _settled(workflow, case, receipt.final_state)
    receipt = receipt.model_copy(update=_about(case))
    if workflow.harness is not None:
        if nothing.harness != {workflow.harness.version}:
            return replace(nothing, receipt=receipt, skipped=OTHER_AGENT)
        replies = _replies(record)
        if replies is None:
            return replace(nothing, receipt=receipt, skipped=UNSEEN)
        receipt = receipt.model_copy(update={"replies": replies})
    worked = Worked(case, receipt, note_from(receipt), task.record_id)
    shown = _without_private(workflow, worked, receipt.steps)
    return replace(nothing, receipt=receipt, worked=shown, skipped=None if shown else _TOO_LITTLE)


def _agreed(workflow: Workflow, given: Sequence[Worked]) -> Worked | None:
    """What every expert accepts, done the way the last of them would if the others accept that."""
    ends = [[one.case.expected_state, *one.case.also_right] for one in given]
    shared = [end for end in ends[-1] if all(end in accepted for accepted in ends)]
    if not shared:
        return None
    fits = (one for one in reversed(given) if one.case.expected_state in shared)
    one = next(fits, given[-1])
    own = [one.case.expected_state, *one.case.also_right]
    ways = dict(zip(map(digest_of, own), (one.answer, *one.others), strict=True))
    first, *also = [end for end in own if end in shared]
    case, note = one.case, one.note
    if first != case.expected_state:
        # Nobody else accepts the way they would choose, only another one of theirs.
        case, note = _settled(workflow, case, first), note_from(ways[digest_of(first)])
        one = replace(one, why="")  # That was about the other way.
    case = case.model_copy(update={"also_right": tuple(also)})
    return replace(
        one,
        case=case,
        answer=ways[digest_of(first)].model_copy(update=_about(case)),
        note=note,
        others=tuple(ways[digest_of(end)] for end in also),
    )


def _without_private(workflow: Workflow, worked: Worked, live: Sequence[Step]) -> Worked | None:
    """What the systems held is private evidence, for judging only. Models practise with what the
    live work or the expert's own steps showed. The rest is made up."""
    others = [step for other in worked.others for step in other.steps]
    steps = [*live, *worked.answer.steps, *others]
    before = workflow.withhold(worked.case.inputs, worked.case.initial_state, steps)
    if before is None:
        return None
    update = {"initial_state": before, "expected_state": before, "also_right": ()}
    case = worked.case.model_copy(update=update)
    actions = [step.action for step in worked.answer.steps]
    answer = _take(workflow, case, actions, worked.answer.final_message or "")
    if answer.steps != worked.answer.steps:
        return None
    ways = []
    for other in worked.others:
        actions = [step.action for step in other.steps]
        ways.append(_take(workflow, case, actions, other.final_message or ""))
        if ways[-1].steps != other.steps:
            return None
    answer = answer.model_copy(update={"replies": worked.answer.replies})
    case = _settled(workflow, case, answer.final_state)
    case = case.model_copy(update={"also_right": tuple(way.final_state for way in ways)})
    return replace(
        worked, case=case, answer=answer.model_copy(update=_about(case)), others=tuple(ways)
    ).with_expert_calls()


def _about(case: Case) -> dict[str, Any]:
    return {
        "family": case.family,
        "slices": case.slices,
        "expected_state": case.expected_state,
        "also_right": case.also_right,
        "rubric": case.rubric,
        "inputs": case.inputs if case.rubric else None,
    }


def _steps(record: Trajectory) -> tuple[list[list[Step]], str]:
    """What the last attempt did, from its events, with everything it handed to others. Where tools
    ran side by side, in the order they were called and in the order they answered."""
    said, open_calls = "", dict[str, tuple[ToolCall, int]]()
    # Whether the model spoke since the last call, and how many calls of that reply are to come.
    spoke, left = False, 0
    begun: list[str] = []
    ended: list[str] = []
    done: dict[str, tuple[ToolCall, int, ToolResult]] = {}
    group = 0
    for event in record.whole(record.latest):
        payload = event.payload
        match event.kind:
            case EventKind.MODEL_RESPONSE:
                said = str(payload.get("text") or "")
                calls = payload.get("tool_calls")
                spoke, left = True, len(calls) if isinstance(calls, list) else 0
            case EventKind.TOOL_CALL:
                # What one reply asked for, or what was asked for before the others had answered.
                left -= 1
                more = bool(open_calls) or payload.get("at_once") is True or left >= 0
                group, spoke = group + (spoke or not more), False
                arguments = cast(dict[str, JsonValue], payload.get("tool_args") or {})
                call = ToolCall(tool=str(payload["tool_name"]), arguments=arguments, text=said)
                said = ""
                open_calls[event.record_id] = call, group
                begun.append(event.record_id)
            case EventKind.TOOL_RESULT:
                asked = str(event.parent_event_id)
                if asked not in open_calls:
                    raise ContractError("not_repeatable", "a result without a call")
                result = ToolResult(
                    status=ToolStatus(str(payload["status"])), result=payload.get("result")
                )
                done[asked] = (*open_calls.pop(asked), result)
                ended.append(asked)
    orders = [begun, ended] if begun != ended else [begun]
    return [_in_order([done[name] for name in order if name in done]) for order in orders], said


def _in_order(done: Sequence[tuple[ToolCall, int, ToolResult]]) -> list[Step]:
    steps, last = list[Step](), None
    for call, group, result in done:
        action = call.model_copy(update={"at_once": group == last})
        steps.append(Step(action=action, result=result))
        last = group
    return steps


def _status(record: Trajectory) -> AttemptStatus:
    name = record.latest
    while (told := str(record.attempts[name][-1].payload.get("status"))) == "continued":
        # It went on in another conversation, because the model no longer saw all of this one.
        name = str(record.attempts[name][-2].payload.get("to"))
    return AttemptStatus(told) if told in set(AttemptStatus) else AttemptStatus.AGENT_ERROR


def _harness(record: Trajectory) -> frozenset[str | None]:
    """Which agents asked the model, by what they call themselves. Empty if nobody recorded it."""
    return frozenset(
        cast(str | None, event.payload.get("harness"))
        for event in record.whole(record.latest)
        if event.kind is EventKind.MODEL_REQUEST
    )


def _read(record: Trajectory) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Each question to the model with its answer, as they were recorded."""
    asked: dict[str | None, dict[str, Any]] = {}
    for event in record.whole(record.latest):
        if event.kind is EventKind.MODEL_REQUEST:
            asked[event.record_id] = event.payload
        elif event.kind is EventKind.MODEL_RESPONSE and event.parent_event_id in asked:
            yield asked[event.parent_event_id], event.payload


def _replies(record: Trajectory) -> tuple[Reply, ...] | None:
    """What the agent showed its model and what that said, call by call. None if that was not
    recorded."""
    asked: dict[str, str] = {}
    found = []
    for event in record.whole(record.latest):
        payload = cast(dict[str, Any], event.payload)
        if event.kind is EventKind.MODEL_REQUEST:
            if not payload.get("messages"):
                return None
            asked[event.record_id] = asked_of(payload["messages"], payload.get("tools") or [])
        elif event.kind is EventKind.MODEL_RESPONSE:
            if event.parent_event_id not in asked or "tool_calls" not in payload:
                return None
            calls = tuple((call["name"], call["arguments"]) for call in payload["tool_calls"])
            about = asked[str(event.parent_event_id)], str(payload.get("text") or "")
            found.append(Reply(asked=about[0], text=about[1], calls=calls))
    return tuple(found) or None


def _repeat(
    workflow: Workflow,
    task: Task,
    before: State,
    steps: list[Step],
    message: str,
    status: AttemptStatus,
    after: State,
) -> tuple[Case, Receipt] | None:
    """The same actions again. A timeout does not say whether the tool did its work, so every
    possibility is tried until the simulator answers as the systems did."""
    timed_out = sorted({s.action.tool for s in steps if s.result.status is ToolStatus.TIMEOUT})
    # What a person who had to approve something did is in the record.
    people = {
        step.action.tool: Fault.APPROVER_AWAY
        if step.result.status is ToolStatus.WAITING
        else Fault.APPROVER_DECLINES
        for step in reversed(steps)
        if step.result.status is ToolStatus.WAITING or step.result.result == DECLINED
    }
    for chosen in itertools.product(_FAULTS, repeat=min(len(timed_out), 4)):
        case = Case(
            case_id=task.source_ref,
            family="unknown",
            inputs=task.inputs,
            initial_state=before,
            expected_state=before,
            faults=people | dict(zip(timed_out, chosen, strict=False)),
        )
        actions = [step.action for step in steps]
        receipt = _take(workflow, case, actions, message, status is AttemptStatus.FINISHED)
        if list(receipt.steps) == steps and after == receipt.final_state:
            return case, receipt
    return None


def _take(
    workflow: Workflow, case: Case, actions: Sequence[ToolCall], message: str, finish: bool = True
) -> Receipt:
    def agent(view: View) -> Action:
        done = len(view.history)
        return actions[done] if done < len(actions) else Finish(message=message)

    limits = Limits(max_steps=len(actions) + 1 if finish else max(len(actions), 1))
    return run_attempt(workflow.spec, workflow.simulator, case, agent, limits).receipt


def done_again(workflow: Workflow, worked: Worked) -> Receipt:
    """The same steps once more, whatever comes of them now."""
    actions = [step.action for step in worked.answer.steps]
    return _take(workflow, worked.case, actions, worked.answer.final_message or "")


def _every_way(workflow: Workflow, case: Case, given: Correction) -> Worked | None:
    """The correction with the other ways its expert accepts, if all can be carried out."""
    worked = _corrected(workflow, case, given)
    if worked is None:
        return None
    others: dict[str, Receipt] = {}
    for way in given.alternatives:
        # On the same day as the first, since they end in tests of the same case.
        other = _corrected(workflow, worked.case, given.model_copy(update={"steps": way}))
        if other is None or other.case.faults != worked.case.faults:
            return None
        if other.answer.final_state != worked.case.expected_state:
            others.setdefault(digest_of(other.answer.final_state), other.answer)
    ends = tuple(other.final_state for other in others.values())
    final = worked.case.model_copy(update={"also_right": ends})
    answer = worked.answer.model_copy(update=_about(final))
    return replace(worked, case=final, answer=answer, others=tuple(others.values()))


def _corrected(workflow: Workflow, case: Case, given: Correction) -> Worked | None:
    """Carry the correction out from the same start.

    If the expert did the work, the steps say where a tool gave no answer. If not, one who looks
    after each timeout wrote it for what happened that day. Otherwise it describes an ordinary
    day, and is taken without the timeouts.
    """
    actions = [
        ToolCall(tool=step.tool, arguments=step.arguments, text=step.text) for step in given.steps
    ]
    own: dict[str, Fault] = {}
    for number, step in enumerate(given.steps):
        if step.timed_out and step.tool not in own:
            # An expert does it again only after finding that nothing had been done.
            again = actions[number].model_copy(update={"text": ""}) in [
                later.model_copy(update={"text": ""}) for later in actions[number + 1 :]
            ]
            own[step.tool] = Fault.TIMEOUT_BEFORE_EFFECT if again else Fault.TIMEOUT_AFTER_EFFECT
    days = [own] if own else [case.faults, {}]
    for faults in days:
        tried = case.model_copy(update={"faults": faults})
        receipt = _take(workflow, tried, actions, given.message)
        if any(step.result.status is ToolStatus.INVALID for step in receipt.steps):
            return None
        if _repeats_a_change(workflow, tried, receipt):
            return None
        if not tried.faults or _looks_after_timeouts(workflow, tried, receipt):
            settled = _settled(workflow, tried, receipt.final_state)
            settled = settled.model_copy(update={"rubric": given.rubric})
            receipt = receipt.model_copy(update=_about(settled))
            note = given.note or note_from(receipt)
            return Worked(settled, receipt, note, given.task_id, why=given.note)
    return None


def _repeats_a_change(workflow: Workflow, case: Case, receipt: Receipt) -> bool:
    """Usually a second try after a timeout that nobody noted. Learning it would be dangerous."""
    actions, done = [step.action for step in receipt.steps], set()
    states = [case.initial_state]
    if len({(a.tool, digest_of(a.arguments)) for a in actions}) == len(actions):
        return False
    for number, action in enumerate(actions):
        states.append(_take(workflow, case, actions[: number + 1], "", finish=False).final_state)
        if states[-1] != states[-2]:
            key = (action.tool, digest_of(action.arguments))
            if key in done:
                return True
            done.add(key)
    return False


def _looks_after_timeouts(workflow: Workflow, case: Case, receipt: Receipt) -> bool:
    actions = [step.action for step in receipt.steps]
    for number, step in enumerate(receipt.steps):
        if step.result.status is ToolStatus.TIMEOUT:
            if number + 1 == len(actions):
                return False
            now = _take(workflow, case, actions[: number + 1], "", finish=False)
            then = _take(workflow, case, actions[: number + 2], "", finish=False)
            if now.final_state != then.final_state:
                return False
    return True


def _settled(workflow: Workflow, case: Case, expected: State) -> Case:
    family, slices = workflow.describe(case.inputs, case.initial_state, expected)
    return case.model_copy(update={"family": family, "slices": slices, "expected_state": expected})


def note_from(receipt: Receipt) -> str:
    """For answers that came without an explanation."""
    done = "; ".join(
        f"{step.action.tool} {json.dumps(step.action.arguments, ensure_ascii=False)}"
        for step in receipt.steps
    )
    return (
        f"Reviewer's note on this request: the right way to handle it is {done or 'no action'}."
        f" Then answer: {receipt.final_message} Do not mention this note."
    )
