"""One full training cycle without a person, inside limits that a person approved beforehand."""

import logging
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Protocol, TypeVar

from pydantic import Field

from autonode_core import live
from autonode_core.continual.journal import Control, Cycle, Ending, Frozen, Journal, Pace
from autonode_core.continual.remote import Permit, Stopped
from autonode_core.contracts import ReleaseDecision, Split
from autonode_core.contracts.base import Contract, Digest, Identifier, Name
from autonode_core.errors import PolicyViolation
from autonode_core.policy.acceptance import AcceptancePolicy, Automation
from autonode_core.selection.diagnose import NextStep

_LOG = logging.getLogger(__name__)

R = TypeVar("R", bound=Contract)


class AutonomyPolicy(Contract):
    """What a person allows cycles to do on their own."""

    workflow: Name
    pace: Pace
    maximum_compute: float = Field(gt=0)
    maximum_attempts: int = Field(default=3, ge=1)
    # Sealed case sets, each opened for one cycle.
    holdouts: tuple[Identifier, ...]
    approved_by: Identifier


class Curated(Contract):
    dataset_id: Identifier


class Diagnosed(Contract):
    next_step: NextStep
    reason: str


class Selected(Contract):
    # None means that no candidate was worth testing.
    candidate: Digest | None
    compute: float = Field(ge=0)
    reason: str


class Tested(Contract):
    # None means the graders disagree or could not decide.
    accepted: bool | None
    evaluation_id: Identifier
    reason: str
    # The reason without anything about a kind of case, for everybody who watches.
    told: str = ""


class Released(Contract):
    decision: ReleaseDecision
    reason: str


# Gives a reason to stop, or None.
Guard = Callable[[], str | None]


class Work(Protocol):
    """Does the steps. Called again with the same key after a crash, a step must pick up the job
    it started under that key, not start a second one.

    A step that starts jobs asks the permit before each one, and cancels them when it has ended.
    """

    def parent(self) -> str: ...

    def policies(self) -> dict[str, str]: ...

    def curate(self, key: str, frozen: Frozen) -> Curated: ...

    def diagnose(self, key: str, data: Curated, frozen: Frozen, permit: Permit) -> Diagnosed: ...

    def select(
        self, key: str, data: Curated, maximum_compute: float, permit: Permit
    ) -> Selected: ...

    def test(self, key: str, candidate: str, holdout: str, permit: Permit) -> Tested: ...

    def release(self, key: str, candidate: str, tested: Tested, guard: Guard) -> Released: ...


class _End(Exception):
    def __init__(self, ending: Ending, reason: str, told: str | None = None) -> None:
        """told replaces a reason that people who watch may not see."""
        super().__init__(reason)
        self.ending, self.reason, self.told = ending, reason, told


def _told(result: Contract) -> str:
    """Why, as everybody who watches may see it."""
    if isinstance(result, Tested):
        passed = {True: "passed", False: "did not pass", None: "a person has to look at it"}
        return result.told or passed[result.accepted]
    return str(getattr(result, "reason", ""))


class _Held(Exception):
    """Suspended or stopped. The journal already says what happens to the cycle."""


def run_cycle(
    journal: Journal,
    frozen: Frozen,
    work: Work,
    policy: AutonomyPolicy,
    acceptance: AcceptancePolicy,
    wait: Callable[[int], None] = lambda attempt: None,
    watched: Callable[[], AbstractContextManager[Any]] = nullcontext,
) -> Cycle:
    """Run this cycle to its end, or carry on where it was. An open cycle means it is suspended.

    wait is called before another attempt at a failed step. watched is open while there is work.
    """
    if frozen.workflow != policy.workflow:
        raise PolicyViolation("wrong_workflow", f"the approval is for {policy.workflow}")
    with journal.only_runner(frozen.workflow):
        cycle = journal.open(frozen, policy.pace)
        if cycle.ending is not None:
            return cycle
        with watched():
            run = _Run(journal, frozen, work, policy, acceptance, wait)
            cycle = _to_its_end(run)
            live.thing("cycle", "end", ending=cycle.ending, reason=run.told or cycle.reason)
            return cycle


def _to_its_end(run: "_Run") -> Cycle:
    journal, cycle_id = run.journal, run.cycle_id
    try:
        run.steps()
    except PolicyViolation as refused:
        return journal.end(cycle_id, Ending.PAUSE, f"not allowed: {refused}")
    except _End as end:
        run.told = end.told
        return journal.end(cycle_id, end.ending, end.reason)
    except _Held:
        held = journal.find(cycle_id)
        assert held is not None
        return held
    raise AssertionError("every path ends the cycle")


class _Permit:
    def __init__(self, journal: Journal, frozen: Frozen) -> None:
        self._journal, self._frozen = journal, frozen

    def ended(self) -> bool:
        cycle = self._journal.find(self._frozen.cycle_id)
        return cycle is None or cycle.ending is not None

    def require(self) -> None:
        state = self._journal.control(self._frozen.workflow)
        if state is not Control.RUNNING or self.ended():
            raise Stopped(f"{self._frozen.workflow} is {state}")


class _Run:
    def __init__(
        self,
        journal: Journal,
        frozen: Frozen,
        work: Work,
        policy: AutonomyPolicy,
        acceptance: AcceptancePolicy,
        wait: Callable[[int], None],
    ) -> None:
        self.journal, self._frozen, self._work = journal, frozen, work
        self._policy, self._acceptance, self._wait = policy, acceptance, wait
        self.cycle_id = frozen.cycle_id
        self._permit = _Permit(journal, frozen)
        self.told: str | None = None

    def steps(self) -> None:
        work, permit = self._work, self._permit
        data = self._step("curate", Curated, lambda key: work.curate(key, self._frozen))
        found = self._step(
            "diagnose", Diagnosed, lambda key: work.diagnose(key, data, self._frozen, permit)
        )
        if found.next_step is NextStep.NOTHING:
            raise _End(Ending.RETAIN, found.reason)
        if found.next_step is not NextStep.TRAIN:
            # Repairs outside the model are for people to make.
            raise _End(Ending.PAUSE, f"{found.next_step}: {found.reason}")

        limit = self._policy.maximum_compute
        chosen = self._step("select", Selected, lambda key: work.select(key, data, limit, permit))
        if chosen.compute > limit:
            raise _End(Ending.PAUSE, f"used {chosen.compute:g} of {limit:g} compute")
        if chosen.candidate is None:
            raise _End(Ending.RETAIN, chosen.reason)
        candidate = chosen.candidate

        holdout = self.journal.take_holdout(self.cycle_id, self._policy.holdouts)
        if holdout is None:
            raise _End(Ending.PAUSE, "every sealed case set has been used")
        tested = self._step("test", Tested, lambda key: work.test(key, candidate, holdout, permit))
        if tested.accepted is None:
            raise _End(Ending.PAUSE, f"grading is uncertain: {tested.reason}", _told(tested))
        if not tested.accepted:
            raise _End(Ending.QUARANTINE, tested.reason, _told(tested))

        self._acceptance.require_automatic(Automation.ROLLBACK, frozenset())
        self._acceptance.require_automatic(Automation.PROMOTE, frozenset({Split.RELEASE}))
        released = self._step(
            "release", Released, lambda key: work.release(key, candidate, tested, self._objection)
        )
        ending = {
            ReleaseDecision.PROMOTE: Ending.PROMOTE,
            ReleaseDecision.ROLLBACK: Ending.ROLLBACK,
            ReleaseDecision.RETAIN: Ending.RETAIN,
        }.get(released.decision, Ending.PAUSE)
        raise _End(ending, released.reason)

    def _objection(self) -> str | None:
        """Asked by a rollout before it starts and before it promotes."""
        state = self.journal.control(self._frozen.workflow)
        if state is Control.STOPPED:
            return "an emergency stop"
        cycle = self.journal.find(self.cycle_id)
        if cycle is None or cycle.ending is not None:
            # Stopped and resumed since: this cycle must not come back to life.
            return "the cycle was stopped"
        if self._work.policies() != self._frozen.policies:
            return "a policy changed"
        if self._work.parent() != self._frozen.parent:
            return "another release came first"
        return None

    def _step(
        self,
        name: str,
        result_type: type[R],
        do: Callable[[str], R],
    ) -> R:
        """Run a step once. What it returned is kept, and used again after a restart."""
        saved = self.journal.result(self.cycle_id, name)
        if saved is not None:
            kept = result_type.model_validate_json(saved)
            live.thing("step", name, state="done", kept=True, reason=_told(kept))
            return kept
        problem = shown = "the process stopped"
        tried = 0
        while True:
            self._require_running()
            if tried:
                self._wait(tried)
                self._require_running()
            try:
                if not self.journal.attempt(self.cycle_id, name, self._policy.maximum_attempts):
                    often = f"{name} failed too often, last: "
                    raise _End(Ending.PAUSE, often + problem, often + shown)
                live.thing("step", name, state="running")
                result = do(f"{self.cycle_id}/{name}")
            except PolicyViolation as refused:
                raise _End(Ending.PAUSE, f"{name} is not allowed: {refused}") from refused
            except _End:
                raise
            except Stopped:
                self.journal.give_back(self.cycle_id, name)
                self._require_running()
                # Resumed in the meantime.
                continue
            except Exception as error:
                tried += 1
                problem = f"{type(error).__name__}: {error}"
                # The journal keeps only the last problem, and only if every try fails.
                _LOG.warning("%s failed (%s)", name, problem, exc_info=True)
                if name == "test":
                    live.sealed(error)
                shown = live.told(error)
                live.thing("step", name, state="failed", problem=shown)
                live.note(f"{name} failed: {shown}", alarm=True)
                continue
            self.journal.save(self.cycle_id, name, result.model_dump_json())
            live.thing("step", name, state="done", reason=_told(result))
            return result

    def _require_running(self) -> None:
        cycle = self.journal.find(self.cycle_id)
        if cycle is None or cycle.ending is not None:
            raise _Held
        if self.journal.control(self._frozen.workflow) is not Control.RUNNING:
            raise _Held
        if self._work.policies() != self._frozen.policies:
            raise _End(Ending.PAUSE, "a policy changed during the cycle")
