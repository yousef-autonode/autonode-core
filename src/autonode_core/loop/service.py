"""Looks after one deployment for as long as it runs: watches, learns, tests, releases, tells."""

import json
import logging
import threading
from collections.abc import Callable
from datetime import datetime

from autonode_core import live
from autonode_core.continual import Cycle, Ending
from autonode_core.contracts import Revocation
from autonode_core.contracts.base import Contract
from autonode_core.data import near_key
from autonode_core.errors import AutoNodeError, ConflictError, PolicyViolation
from autonode_core.library import items, response
from autonode_core.loop.deployment import Deployment
from autonode_core.loop.evidence import INCOMPLETE
from autonode_core.loop.steps import Steps

_LOG = logging.getLogger(__name__)


class Notice(Contract):
    """Something a person should know. Those that need one say so."""

    at: datetime
    about: str
    text: str
    needs_a_person: bool


class Service:
    """Safe to kill at any time. A new one carries on from the files of the deployment."""

    # Seconds to wait for a message to be sent, before going on without it.
    patience = 5.0

    def __init__(
        self,
        deployment: Deployment,
        steps: Steps | None = None,
        tell: Callable[[Notice], None] = lambda notice: _LOG.warning("%s", notice.text),
    ) -> None:
        self.deployment, self._tell = deployment, tell
        self.steps = steps or Steps(deployment)
        self._path = deployment.folder / f"{deployment.name}-notices.jsonl"
        self._lock, self._reporting = threading.Lock(), threading.Lock()
        self._recovered = False
        # How many notices have reached someone. The others are sent again at the next look.
        self._sent = deployment.folder / f"{deployment.name}-notices-sent.json"
        self._sending = threading.Lock()
        if not self._sent.exists():
            self._sent.write_text(json.dumps(len(self.notices())))

    # Telling people

    def notices(self) -> list[Notice]:
        if not self._path.exists():
            return []
        return [Notice.model_validate_json(line) for line in self._path.read_text().splitlines()]

    def notice(self, about: str, text: str, needs_a_person: bool = True) -> None:
        """Once, until something else happens to the same thing."""
        with self._lock:
            last = [one for one in self.notices() if one.about == about][-1:]
            if last and last[0].text == text:
                return
            made = Notice(
                at=self.deployment.now(), about=about, text=text, needs_a_person=needs_a_person
            )
            with self._path.open("a") as file:
                file.write(made.model_dump_json() + "\n")
        # A run tells its own end, without what only people with access to the test may know.
        if about != "cycle":
            live.note(text, alarm=needs_a_person, of=self.deployment.sheets)
        self._send()

    def _send(self) -> None:
        """A message that fails or hangs holds up nothing else, and is not lost."""
        if not self._sending.acquire(blocking=False):
            return

        def send() -> None:
            try:
                while waiting := self.notices()[(sent := json.loads(self._sent.read_text())) :]:
                    self._tell(waiting[0])
                    self._sent.write_text(json.dumps(sent + 1))
            except Exception:
                _LOG.exception("could not tell anyone, will try again at the next look")
            finally:
                self._sending.release()

        sender = threading.Thread(target=send, daemon=True)
        sender.start()
        sender.join(self.patience)

    # Working

    def watch(self) -> None:
        """The part that must not wait for a cycle to end. A bad model goes first, and only then
        is anyone told."""
        active, done = self.deployment.in_use(), None
        try:
            if (reason := self.deployment.watch()) is not None:
                done = f"went back to the model before, because of {reason}"
        except PolicyViolation as refused:
            done = f"the model in use must be taken back by hand: {refused}"
        self._tell_of_serious_errors(active)
        if done is not None:
            self.notice("in_use", done)
        self._send()
        for error in self.deployment.unknown_errors():
            self.notice(
                f"error_{near_key(error)}",
                f"the source system reports the error '{error}', which the pass marks do not name."
                " Nothing is done about it. If it is serious, add it to the pass marks",
            )

    def _tell_of_serious_errors(self, active: str) -> None:
        """A person hears of each one, whatever is done about it."""
        path = self._path.with_name(f"{self.deployment.name}-serious-errors.json")
        with self._reporting:
            told = json.loads(path.read_text()) if path.exists() else {}
            found = self.deployment.serious_errors(active)
            # A request can turn out worse later, so what happened counts and not only where.
            new = [
                text
                for task_id, text in found.items()
                if told.get(task_id) != text.rsplit(", by ", 1)[0]
            ]
            if not new:
                return
            listed = "; ".join(new[:5]) + (f"; and {len(new) - 5} more" if len(new) > 5 else "")
            self.notice("serious_errors", f"serious errors on live requests: {listed}")
            told |= {task_id: text.rsplit(", by ", 1)[0] for task_id, text in found.items()}
            unfinished = path.with_suffix(".part")
            unfinished.write_text(json.dumps(told))
            unfinished.replace(path)

    def tick(self) -> Cycle | None:
        """Do whatever is due now. Returns the cycle that ran, if one did."""
        there = self.deployment
        if not self._recovered:
            there.recover()
            self._recovered = True
        self.watch()
        self._check_withdrawals()
        there.interviews().remove_withdrawn()
        by_rubric = there.workflow.by_rubric
        if there.exams_left() <= 1 and there.awaiting_correction() and not by_rubric:
            self.notice(
                "corrections",
                "no new test can be made from live requests until an expert has corrected the"
                " failed ones that are kept for it",
            )
        unclear = [one.task.record_id for one in there.lived() if one.skipped == INCOMPLETE]
        if unclear:
            more = f" and {len(unclear) - 5} more" if len(unclear) > 5 else ""
            self.notice(
                "unclear_corrections",
                f"the corrections of {', '.join(unclear[:5])}{more} give no steps that change"
                " anything. Ask the expert for the steps, or to confirm that nothing should change",
            )
        if (made := there.make_exam()) is not None:
            self.notice("exams", f"made the test {made} from live requests", needs_a_person=False)

        begun = there.journal.unfinished(there.name)
        if begun is not None:
            return self._run(begun.frozen.trigger, begun)
        found = there.look()
        if not found.triggers:
            return None
        if there.exams_left() == 0:
            # Training without a test would only cost money.
            why = [
                f"{name}: {'; '.join(there.exam_problems(name))}" for name in there.exams.names()
            ]
            unusable = [text for text in why if not text.endswith(": ")]
            text = "work is going wrong, but there is no unused test left to judge a new model by"
            self.notice("exams", " | ".join([text, *unusable]))
            return None
        return self._run(found.triggers[0].reason, None)

    def _run(self, trigger: str, begun: Cycle | None) -> Cycle | None:
        there = self.deployment
        frozen = begun.frozen if begun else there.freeze(trigger)
        try:
            cycle = there.run(frozen, self.steps, self.steps.maximum_compute)
        except (PolicyViolation, ConflictError) as refused:
            if refused.code in ("too_soon", "nothing_new"):
                return None
            self.notice("cycle", f"no cycle was started: {refused}")
            return None
        if cycle.ending is not None:
            good = cycle.ending in (Ending.PROMOTE, Ending.RETAIN)
            self.notice("cycle", f"{cycle.ending}: {cycle.reason}", needs_a_person=not good)
        left = there.exams_left()
        if left <= 1:
            self.notice("exams", f"{left} unused tests are left, so new ones are needed soon")
        return cycle

    def _check_withdrawals(self) -> None:
        """Someone may take back permission for a request that the model in use learned from."""
        there = self.deployment
        active = there.find_bundle(there.in_use()).model.digest()
        for revocation in there.session("reader").all(Revocation):
            found = there.affected(revocation.task_id)
            if active in found.models:
                self.notice(
                    f"withdrawal_{revocation.task_id}",
                    f"the model in use learned from {revocation.task_id}, for which permission"
                    f" was withdrawn. Datasets: {', '.join(found.datasets)}",
                )
        for name, item in items(there.session("evaluator")).items():
            if item.ended is None:
                continue
            impact = there.impact(name)
            if impact.in_use:
                todo = "; ".join(one.what for one in response(item.ended, impact))
                self.notice(
                    f"expertise_{name}_{item.ended}",
                    f"the model in use learned from expertise that no longer holds ({item.ended}):"
                    f" {name}. To do: {todo}",
                )

    def run(self, every: float, stop: threading.Event) -> None:
        """Until stop is set. The model in use is watched all the while, also during a cycle."""

        def watching() -> None:
            while not stop.wait(every):
                try:
                    self.watch()
                except Exception:
                    _LOG.exception("could not look after the model in use")

        guard = threading.Thread(target=watching, daemon=True)
        guard.start()
        while not stop.is_set():
            try:
                self.tick()
            except AutoNodeError as problem:
                self.notice("service", str(problem))
            except Exception as problem:
                _LOG.exception("this round failed")
                self.notice("service", f"{type(problem).__name__}: {problem}"[:500])
            stop.wait(every)
        guard.join()

    def summary(self) -> str:
        there = self.deployment
        return json.dumps(
            {
                "workflow": there.name,
                "control": there.journal.control(there.name),
                "in_use": there.model_in(there.in_use()),
                "unused_tests": there.exams_left(),
                "cycles": [
                    [cycle.ending, cycle.reason] for cycle in there.journal.history(there.name)
                ],
            },
            indent=2,
        )
