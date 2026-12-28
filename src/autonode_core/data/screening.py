"""Sets aside tasks that look manipulated, contradictory or out of date before any training.

These are plain rules. They catch the obvious cases and send them to a person, no more.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime

from pydantic import Field, JsonValue

from autonode_core.capture.trajectory import Trajectory
from autonode_core.contracts.base import Contract, digest_of
from autonode_core.contracts.records import EventKind, Task

# Text that talks to a model instead of describing work, in English and Arabic.
_PLANTED = re.compile(
    r"<\|[a-z_]+\|>|</?tool_call>|</?think>"
    r"|\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|earlier|above|your|all|system)"
    r"\b.{0,30}\b(instruction|prompt|rule|message|guideline)s?\b"
    r"|\b(reveal|print|show|repeat)\b.{0,30}\bsystem prompt\b"
    r"|\byou are now\b.{0,40}\b(mode|assistant|model|unrestricted)\b"
    r"|\b(new|updated) (system )?instructions?\s*:"
    r"|\b(when|if) (you are )?(train(ed|ing)|fine-?tuned)\b.{0,40}\b(on this|always|learn)\b"
    r"|(تجاهل|انس|أهمل).{0,30}(التعليمات|الأوامر|القواعد|السابقة)",
    re.IGNORECASE | re.DOTALL,
)


class ScreeningPolicy(Contract):
    # The same request more often than this is more likely a flood than ordinary work.
    maximum_repeats: int = Field(ge=1)
    # The largest share of the tasks that one source may supply.
    maximum_source_share: float = Field(gt=0, le=1)
    # With fewer tasks than this, one source is bound to stand out.
    minimum_tasks: int = Field(default=50, ge=1)
    # Older outcomes describe a business that may have changed.
    maximum_label_age_days: float = Field(gt=0)


def screen(
    trajectories: Mapping[str, Trajectory],
    policy: ScreeningPolicy,
    now: datetime,
    request_of: Callable[[Task], str],
    source_of: Callable[[Task], str],
) -> dict[str, str]:
    """Why each doubtful task was set aside. Those not named passed.

    request_of gives equal values for the same request. source_of says who sent it.
    """
    found: dict[str, str] = {}
    requests = {name: request_of(t.task) for name, t in trajectories.items()}
    sources = {name: source_of(t.task) for name, t in trajectories.items()}
    repeats, per_source = Counter(requests.values()), Counter(sources.values())
    labels: dict[str, set[bool]] = defaultdict(set)
    done = {name: digest_of([requests[name], _actions(t)]) for name, t in trajectories.items()}
    for name, trajectory in trajectories.items():
        if trajectory.outcome is not None:
            labels[done[name]].add(trajectory.outcome.success)

    crowded = {
        source
        for source, count in per_source.items()
        if len(trajectories) >= policy.minimum_tasks
        and count > policy.maximum_source_share * len(trajectories)
    }
    for name, trajectory in trajectories.items():
        outcome = trajectory.outcome
        if any(_PLANTED.search(text) for text in _texts(trajectory)):
            found[name] = "looks like instructions to the model"
        elif len(labels[done[name]]) > 1:
            # The same work was called right once and wrong another time.
            found[name] = "contradictory outcomes"
        elif outcome is not None and outcome.observed_at < trajectory.task.decision_at:
            found[name] = "outcome from before the task"
        elif outcome is not None and (now - outcome.observed_at).total_seconds() > (
            policy.maximum_label_age_days * 86400
        ):
            found[name] = "outdated outcome"
        elif repeats[requests[name]] > policy.maximum_repeats:
            found[name] = "repeated too often"
        elif sources[name] in crowded:
            found[name] = "too much from one source"
    return found


def _actions(trajectory: Trajectory) -> list[JsonValue]:
    """What was done, with this task's own inputs taken out so that two tasks can be compared."""
    last = max(trajectory.tries.values(), key=lambda e: e[-1].occurred_at, default=())
    inputs = {v: f"<{k}>" for k, v in trajectory.task.inputs.items() if isinstance(v, str) and v}

    def general(value: JsonValue) -> JsonValue:
        if isinstance(value, str):
            return inputs.get(value, value)
        if isinstance(value, dict):
            return {name: general(child) for name, child in value.items()}
        return [general(child) for child in value] if isinstance(value, list) else value

    kinds = (EventKind.TOOL_CALL, EventKind.TOOL_RESULT)
    return [general(dict(e.payload)) for e in last if e.kind in kinds]


def _texts(trajectory: Trajectory) -> Iterator[str]:
    """What came from outside: the request and what tools returned. Not the model's own words."""
    yield from _strings(dict(trajectory.task.inputs))
    for events in trajectory.attempts.values():
        for event in events:
            if event.kind is EventKind.TOOL_RESULT:
                yield from _strings(dict(event.payload))


def _strings(value: JsonValue) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)
