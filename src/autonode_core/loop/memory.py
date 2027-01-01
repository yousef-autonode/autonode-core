"""What a model may look up while it works: how experts handled similar requests, and the library.

A correction helps from the same day on, long before the next training. What people wrote is shown
as they wrote it, never summed up by a model.
"""

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from autonode_core.contracts.expertise import Expertise
from autonode_core.data.dataset import near_key
from autonode_core.environments import Case
from autonode_core.loop.workflow import Worked, Workflow
from autonode_core.models import Decoding, Engine, Generation
from autonode_core.models.engine import Message
from autonode_core.training.teacher import instruct, quoted


@dataclass(frozen=True)
class Entry:
    text: str
    words: frozenset[str]
    # The live tasks and library items it was made from, each as its kind and name.
    sources: tuple[tuple[str, str], ...]
    # What it must not be shown with, because it would give the answer away.
    same: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Recalled:
    # Empty if nothing is similar.
    text: str
    sources: tuple[tuple[str, str], ...] = ()


class Memory:
    def __init__(self, entries: Iterable[Entry], count: int) -> None:
        """count is how many entries are shown with a request at most."""
        self._entries, self._count = list(entries), count
        found = Counter(word for entry in self._entries for word in entry.words)
        # A word that is in every note says nothing about which one fits.
        self._worth = {w: math.log(1 + len(self._entries) / n) for w, n in found.items()}

    def recall(self, request: str, but: frozenset[str] = frozenset()) -> Recalled:
        """The most similar entries, without those that share one of the marks in but."""
        words = _words(request)
        rated = []
        for entry in self._entries:
            if entry.same & but:
                continue
            shared = sum(self._worth[word] for word in sorted(words & entry.words))
            if shared:
                size = math.sqrt(sum(self._worth[word] ** 2 for word in sorted(entry.words)))
                rated.append((-shared / size, entry.text, entry))
        chosen = [entry for *_, entry in sorted(rated, key=lambda one: one[:2])[: self._count]]
        if not chosen:
            return Recalled("")
        sources = dict.fromkeys(source for entry in chosen for source in entry.sources)
        return Recalled(quoted(entry.text for entry in chosen), tuple(sources))


def from_work(workflow: Workflow, worked: Sequence[Worked]) -> list[Entry]:
    found = []
    for one in worked:
        sources = [("expertise", name) for name in one.taught_by]
        sources += [("task", one.origin)] if one.origin else []
        request = " ".join(str(value) for value in one.case.inputs.values())
        text = handled(one) + (f"\nWhy: {one.why}" if one.why else "")
        found.append(Entry(text, _words(request), tuple(sources), marks(workflow, one.case)))
    return found


def from_library(items: Iterable[tuple[Expertise, frozenset[str]]]) -> list[Entry]:
    """Each item comes with the marks of the requests that it is about."""
    found = []
    for one, same in items:
        lines = [f"An expert said: {one.statement}"]
        lines += [f"Why: {one.reason}"] if one.reason else []
        lines += [f"Except: {told}" for told in one.exceptions]
        about = " ".join([one.case, *(f"{k} {v}" for k, v in one.known.items()), *lines])
        found.append(Entry("\n".join(lines), _words(about), (("expertise", one.record_id),), same))
    return found


def marks(workflow: Workflow, case: Case) -> frozenset[str]:
    """Two requests that share one of these are about the same thing."""
    return frozenset(
        (
            f"case {case.case_id}",
            f"family {case.family}",
            f"group {workflow.group_of(case)}",
            f"request {workflow.request_of(case)}",
        )
    )


def handled(one: Worked) -> str:
    """What was asked, and what the expert did, step by step."""
    steps = [
        f"{step.action.text} {step.action.tool}({_json(step.action.arguments)}) gives "
        f"{_json(step.result.model_dump(mode='json', exclude_none=True))}".strip()
        for step in one.answer.steps
    ]
    asked = f"Request: {_json(dict(one.case.inputs))}"
    return "\n".join([asked, *steps, f"Reply: {one.answer.final_message or ''}"])


class Recalling:
    """An engine whose model sees what the memory holds about the request at hand."""

    def __init__(self, engine: Engine, memory: Callable[[], Memory]) -> None:
        self._engine, self._memory = engine, memory

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        found = self._memory().recall(messages[1]["content"])
        told = instruct(messages, found.text) if found.text else messages
        said = self._engine.generate(told, tools, decoding)
        # Whoever keeps the answer has to know what it rests on.
        return replace(said, shown=found.sources)


def _words(text: str) -> frozenset[str]:
    return frozenset(near_key(text).split())


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
