"""Sends every live request to the model that should handle it, and remembers which one did.

Agents ask it as if it were one model. A request stays with the model that began it.
"""

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from autonode_core.contracts import ReleaseDecision
from autonode_core.models import Decoding, Engine, Generation
from autonode_core.models.engine import Message
from autonode_core.release import Rollout, Served, Shadow


class Router:
    def __init__(self, in_use: Callable[[], tuple[str, Engine]], log: Path) -> None:
        """in_use gives the digest of the bundle in use, and its engine. log survives a restart."""
        self._in_use, self._log = in_use, log
        self._lock = threading.Lock()
        self._served: dict[str, list[str]] = {}
        self._shown: dict[str, dict[tuple[str, str], None]] = {}
        if log.exists():
            for line in log.read_text().splitlines():
                unit, bundle, *shown = json.loads(line)
                if shown:
                    sources = (tuple(source) for source in shown[0])
                    self._shown.setdefault(unit, {}).update(dict.fromkeys(sources))
                else:
                    self._served.setdefault(unit, []).append(bundle)
        self._rollout: Rollout | None = None
        self._begun: set[str] = set()
        self.shadow: Shadow | None = None

    @property
    def rollout(self) -> Rollout | None:
        return self._rollout

    @rollout.setter
    def rollout(self, rollout: Rollout | None) -> None:
        with self._lock:
            self._rollout, self._begun = rollout, set()

    def engine_for(self, unit: str) -> Engine:
        return _Unit(self, unit)

    def served_by(self, unit: str) -> tuple[str, ...]:
        """The bundles that answered for this unit. More than one after a failure."""
        with self._lock:
            return tuple(self._served.get(unit, ()))

    def shown_to(self, unit: str) -> tuple[tuple[str, str], ...]:
        """The notes from earlier work that a model saw when it answered for this unit."""
        with self._lock:
            return tuple(self._shown.get(unit, ()))

    def begun_in_rollout(self, unit: str) -> bool:
        with self._lock:
            return unit in self._begun

    def note(self, served: Served) -> None:
        """For a rollout to tell who answered."""
        self._note(served.unit, served.bundle)

    def _note(self, unit: str, bundle: str) -> None:
        with self._lock:
            known = self._served.setdefault(unit, [])
            if bundle in known:
                return
            known.append(bundle)
            with self._log.open("a") as log:
                log.write(json.dumps([unit, bundle]) + "\n")

    def _note_shown(self, unit: str, sources: tuple[tuple[str, str], ...]) -> None:
        with self._lock:
            known = self._shown.setdefault(unit, {})
            if new := [source for source in sources if source not in known]:
                known.update(dict.fromkeys(new))
                with self._log.open("a") as log:
                    log.write(json.dumps([unit, "", new]) + "\n")

    def generate(
        self, unit: str, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        said = self._answer(unit, messages, tools, decoding)
        if said.shown:
            self._note_shown(unit, said.shown)
        return said

    def _answer(
        self, unit: str, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        with self._lock:
            rollout = self._rollout
            if rollout is not None and rollout.decision is ReleaseDecision.STAGE:
                if unit not in self._served:
                    self._begun.add(unit)
            joins = rollout is not None and unit in self._begun
        if rollout is not None and joins:
            return rollout.engine_for(unit).generate(messages, tools, decoding)
        bundle, engine = self._in_use()
        shadow = self.shadow
        # Noted first, so that a request is never without a name for who began it.
        self._note(unit, bundle)
        return (shadow or engine).generate(messages, tools, decoding)


class _Unit:
    def __init__(self, router: Router, unit: str) -> None:
        self._router, self._unit = router, unit

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        return self._router.generate(self._unit, messages, tools, decoding)
