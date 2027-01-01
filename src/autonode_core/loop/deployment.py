"""One workflow at one customer: its records, its models, and the work that comes in.

Everything it knows is on disk, so after a crash a new one carries on where the last one was.
"""

import json
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from autonode_core import live
from autonode_core.continual import (
    Always,
    AutonomyPolicy,
    Cycle,
    Frozen,
    JobBook,
    Journal,
    ObservationPolicy,
    Pace,
    Permit,
    Reading,
    Trigger,
    TriggerPolicy,
    Work,
    detect,
    observe,
    run_cycle,
)
from autonode_core.contracts import (
    Correction,
    Evaluation,
    Event,
    Method,
    Outcome,
    Release,
    ReleaseDecision,
    Revocation,
    Task,
)
from autonode_core.contracts.base import digest_of, utc_now
from autonode_core.contracts.expertise import Expertise, Purpose, StatusChange
from autonode_core.contracts.records import Record
from autonode_core.contracts.rubric import SERIOUS_ERROR
from autonode_core.data import Affected, affected_by, learned_from, near_key
from autonode_core.environments import Case, Receipt
from autonode_core.errors import ContractError
from autonode_core.evaluation import CaseScore, grade_all
from autonode_core.library import (
    Impact,
    Interviews,
    People,
    Suggest,
    Website,
    impact_of,
    stopped,
    usable,
)
from autonode_core.loop.evidence import Known, Lived, relive
from autonode_core.loop.exams import (
    CaseSets,
    Exams,
    Seen,
    Spent,
    group_mark,
    request_mark,
    reserved,
)
from autonode_core.loop.memory import Memory, Recalling, from_library, from_work, marks
from autonode_core.loop.platform import (
    UNTRAINED,
    Asked,
    Platform,
    Questions,
    Sets,
    opening,
    pause,
    untrained_name,
)
from autonode_core.loop.router import Router
from autonode_core.loop.workflow import Worked, Workflow
from autonode_core.models import Engine, ModelManifest
from autonode_core.models.exact import Shown, difference
from autonode_core.policy import AcceptancePolicy, AccessPolicy, Identity, Role, Use
from autonode_core.release import Bundle, Rollout, in_use, recover, withdraw
from autonode_core.selection import CausePolicy, DiagnosisPolicy, TrialPolicy, TuningPolicy
from autonode_core.store import Ledger, Session


@dataclass(frozen=True)
class Plan:
    """What people decide for one deployment before anything runs."""

    observation: ObservationPolicy
    trigger: TriggerPolicy
    trials: TrialPolicy
    pace: Pace = field(
        default_factory=lambda: Pace(minimum_seconds_between=86_400, minimum_new_outcomes=50)
    )
    diagnosis: DiagnosisPolicy = field(
        default_factory=lambda: DiagnosisPolicy(
            minimum_failures=20, maximum_outside_share=0.3, enough_repaired=0.9
        )
    )
    # Tries some failures again with one thing changed at a time. None leaves that out.
    causes: CausePolicy | None = field(default_factory=CausePolicy)
    # Looks for the best settings of each method first, all under the same limits.
    tuning: TuningPolicy | None = None
    # The compute for finding out which methods can be tried at all.
    preparation: float = 3600
    # Worked requests from the workflow's own supply, on top of the live ones.
    practice: int = 1200
    # How many requests show whether advice, the teacher and the corrections help.
    qualify: int = 200
    minimum_examples: int = 20
    # At full effort. Reinforcement learning is measured in steps, the others in requests.
    reinforcement_steps: int = 150
    # Settings for every job of a method, such as more passes for a small model. What tuning or a
    # recipe says comes first.
    settings: Mapping[Method, Mapping[str, Any]] = field(default_factory=dict)
    parallel_trials: int = 1
    # Copied to a candidate before it handles anything itself.
    shadowed: int = 100
    rollout_share: float = 0.5
    # Outcomes that each of the two models needs during a release, and how long they may take.
    minimum_outcomes: int = 300
    release_seconds: float = 3600
    pace_after_seconds: float | None = 600
    minimum_live_gain: float = 0.0
    # Live requests of this share of all kinds are kept for tests.
    reserved_share: float = 0.1
    # How many kinds of request a test needs at least.
    minimum_groups: int = 20
    # How many notes from earlier work every model is shown with a request, in live work and in
    # tests alike. Turning it on changes what the live models do, so people decide it.
    memory: int = 0
    # Whether those notes may also show other people's requests, word for word, with what an expert
    # did about them. Without it they hold only what the library says.
    remember_requests: bool = False
    # How many attempts and copies run at once.
    parallel: int = 4


class Deployment:
    def __init__(
        self,
        folder: Path,
        platform: Platform,
        work: str,
        workflow: Workflow,
        access: AccessPolicy,
        acceptance: AcceptancePolicy,
        base: ModelManifest,
        environment: dict[str, str],
        plan: Plan,
        exams: Path,
        name: str | None = None,
        ledger: Ledger | None = None,
        now: Callable[[], datetime] = utc_now,
        wait: Callable[[], None] | None = None,
    ) -> None:
        """work is the name under which workers know this workflow, and name this deployment's.

        wait passes the time while a release waits for live work. By default five seconds.
        """
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.platform, self.work, self.workflow = folder, platform, work, workflow
        self.name = name or work
        self.access, self.acceptance, self.plan = access, acceptance, plan
        if workflow.by_rubric and SERIOUS_ERROR not in acceptance.unacceptable_errors:
            raise ContractError("no_limit", f"the pass marks do not mention {SERIOUS_ERROR}")
        if plan.memory:
            notes = "library and requests" if plan.remember_requests else "library"
            environment = {**environment, "memory": str(plan.memory), "remembered": notes}
        if workflow.harness is not None:
            if plan.memory:
                raise ContractError(
                    "no_memory", "only Core's own agent can look things up while it works"
                )
            # A model is released for the agent it was tested with.
            environment = {**environment, "agent": workflow.harness.version}
        self.base, self.environment = base, environment
        self.now, self.wait = now, wait or pause(5)
        self.ledger = ledger or Ledger(folder / f"{self.name}.sqlite")
        self.journal = Journal(folder / "journal.sqlite", clock=lambda: self.now().timestamp())
        self.book = JobBook(folder / "jobs.sqlite")
        # Where people can watch. Jobs on other machines write to the same place.
        self.sheets: live.Store = getattr(platform, "sheets", None) or live.Folder(folder / "live")
        self.exams = Exams(exams)
        self.spec = workflow.spec
        self._lock = threading.Lock()
        # Held while deciding which bundle is in use, so that two do not go back at once.
        self._releasing = threading.RLock()
        self._bundles = folder / f"{self.name}-bundles.json"
        # What was in use when this deployment began. Every release leads back to it, so it stays
        # the same when the base model or the software is another one later.
        self.original = self._first_bundle() or self.keep(self.bundle(base, None)).digest()
        self._models = folder / "models.json"
        if not self._models.exists():
            self._models.write_text("{}")
            self.know(UNTRAINED, base)
        elif base.digest() not in json.loads(self._models.read_text()):
            # Earlier models still come from the earlier base, which keeps its name.
            self.know(untrained_name(base), base)
        self._engines: dict[str, Engine] = {}
        self._deciding = threading.Lock()
        self._current: str | None = None
        self._read_to = 0
        self._ours: set[str] = set()
        self._tasks_to = 0
        self.router = Router(self._serving, folder / f"{self.name}-served.jsonl")
        self._relived: tuple[tuple[int, int | None], list[Lived]] | None = None
        self._memory: Memory | None = None
        self._memory_to, self._memory_tests = 0, tuple[str, ...]()
        self._waiting = False
        self._known: Known = {}
        self._shows: dict[str, Shown | None] = {}
        self._recalling = threading.Lock()

    def session(self, role: str) -> Session:
        who = next(i for i in self.access.identities if i.role == role)
        return self.ledger.session(self.access, who)

    def interviews(
        self, decisions: Sequence[str] = (), suggest: Suggest | None = None, held_out: float = 0.0
    ) -> Interviews:
        """Where experts are asked about their work. Nothing that a sealed test holds is shown."""
        return Interviews(
            self.session("reader"),
            self.folder / f"{self.name}-interviews",
            self.spec.task_family,
            decisions,
            suggest,
            self.exams.shows,
            held_out,
        )

    def website(
        self, address: tuple[str, int], interviews: Interviews | None = None, secure: bool = True
    ) -> Website:
        """For experts and approvers. Each gets a code with the command autonode person."""

        def approver(name: str) -> Session:
            who = Identity(name=name, role=Role.APPROVER)
            return self.ledger.session(self.access, who)

        people = People(self.folder / "people.json")
        return Website(address, interviews or self.interviews(), people, approver, secure)

    def close(self) -> None:
        self.ledger.close()
        self.journal.close()
        self.book.close()

    # Which model is which. Bundles are named by digest, folders by name.

    def know(self, name: str, manifest: ModelManifest) -> None:
        with self._lock:
            known = json.loads(self._models.read_text())
            known[manifest.digest()] = [name, manifest.model_dump_json()]
            unfinished = self._models.with_suffix(".part")
            unfinished.write_text(json.dumps(known))
            unfinished.replace(self._models)

    def model(self, digest: str) -> tuple[str, ModelManifest]:
        name, manifest = json.loads(self._models.read_text())[digest]
        return name, ModelManifest.model_validate_json(manifest)

    def bundle(self, model: ModelManifest, evaluation_id: str | None) -> Bundle:
        return Bundle(
            scope_id=self.spec.scope_id,
            model=model,
            task_spec_digest=self.spec.digest(),
            decoding=self.workflow.decoding,
            environment=self.environment,
            evaluation_id=evaluation_id,
        )

    def keep(self, bundle: Bundle) -> Bundle:
        """Remember it as it is, so that it is still known once the software is another."""
        with self._lock:
            known = json.loads(self._bundles.read_text()) if self._bundles.exists() else {}
            if bundle.digest() not in known:
                known[bundle.digest()] = bundle.model_dump(mode="json")
                unfinished = self._bundles.with_suffix(".part")
                unfinished.write_text(json.dumps(known))
                unfinished.replace(self._bundles)
        return bundle

    def _first_bundle(self) -> str | None:
        known = json.loads(self._bundles.read_text()) if self._bundles.exists() else {}
        return next((name for name, one in known.items() if one["evaluation_id"] is None), None)

    @property
    def base_name(self) -> str:
        """The name of the untrained model that training starts from. The platform must know it."""
        return self.model(self.base.digest())[0]

    def find_bundle(self, digest: str) -> Bundle:
        return next(bundle for bundle in self.bundles() if bundle.digest() == digest)

    def bundles(self) -> list[Bundle]:
        """Those that were kept, and those of tests that a crash cut short."""
        evaluations = self.session("evaluator").all(Evaluation)
        known = json.loads(self._models.read_text())
        kept = json.loads(self._bundles.read_text()).values()
        return [Bundle.model_validate(one) for one in kept] + [
            self.bundle(self.model(e.model)[1], e.record_id)
            for e in evaluations
            if e.model in known
        ]

    def model_in(self, bundle: str) -> str:
        """The name of the model inside a bundle."""
        return self.model(self.find_bundle(bundle).model.digest())[0]

    def engine_of(self, bundle: str) -> Engine:
        if bundle not in self._engines:
            engine = self.platform.engine(self.model_in(bundle))
            self._engines[bundle] = Recalling(engine, self.memory) if self.plan.memory else engine
        return self._engines[bundle]

    def in_use(self) -> str:
        return in_use(self.session("releaser"), self.original)

    def _serving(self) -> tuple[str, Engine]:
        """Asked for every reply, so everything is read again only after a new release record,
        whichever process wrote it."""
        with self._deciding:
            releaser = self.session("releaser")
            now = releaser.position()
            if self._current is None or releaser.all(Release, after=self._read_to):
                self._current = self.in_use()
            self._read_to, bundle = now, self._current
        return bundle, self.engine_of(bundle)

    # What happened to the work

    def lived(self, cutoff: int | None = None) -> list[Lived]:
        """Live requests with a trusted outcome, and what can be learned from each."""
        reader = self.session("reader")
        # A withdrawal counts at once, whatever the cutoff, so any new record means looking again.
        when = reader.position(), cutoff
        if self._relived is None or self._relived[0] != when:
            sessions = reader, self.session("evaluator"), self.session("curator")
            found = relive(
                *sessions, self.workflow, self.plan.observation, cutoff, self._known, self._differs
            )
            self._relived = when, [self._with_notes(one) for one in found]
        return self._relived[1]

    def _differs(self, task: str, asked: Mapping[str, Any], said: Mapping[str, Any]) -> str | None:
        """Whether the server read something else than what training would show the model."""
        served = self.router.served_by(task)
        read, messages = said.get("prompt_token_ids"), asked.get("messages")
        if read is None:
            # A door of Core's own ignores such settings.
            settings = {} if served else asked.get("sampling") or {}
            plain = {
                "tool_choice": "auto",
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": "none",
            }
            odd = [n for n, usual in plain.items() if settings.get(n) and settings[n] != usual]
            return f"it was asked with {odd[0]}, and nobody recorded what it read" if odd else None
        if not messages or self.workflow.decoding.thinking or self.router.shown_to(task):
            # With notes from earlier work it read more, and that is known.
            return None
        problem = None
        for name in {self.model_in(one) for one in served} or {self.base_name}:
            if name not in self._shows:
                self._shows[name] = self.platform.shown(name)
            shown = self._shows[name]
            if shown is None:
                return None if served else "it cannot be compared here"
            try:
                problem = difference(shown, messages, asked.get("tools") or [], read)
            except Exception as error:
                # Such as a picture, or a role that the template does not know.
                problem = f"training cannot show it, {error}"[:300]
            if problem is None:
                return None
        return problem

    def _with_notes(self, one: Lived) -> Lived:
        shown = self.router.shown_to(one.task.record_id)
        if one.worked is None or not shown:
            return one
        return replace(one, worked=replace(one.worked, shown=shown))

    def library(self, purpose: Purpose) -> list[Expertise]:
        """What the library allows for this, without what training may not see. Live work becomes
        training material, so what a model looks up needs the same permission."""
        found = usable(self.session("evaluator"), purpose, self.spec.task_family)
        allowed = partial(self.access.allows, use=Use.TRAIN)
        shown = [item.expertise.only(allowed) for item in found]
        return [one for one in shown if all(map(allowed, one.policy_fields()))]

    def free(self, worked: Worked, kept: Seen) -> bool:
        """Whether nothing of it is used for measuring, now or later. kept is what the tests
        hold."""
        return self._open(worked.case, kept)

    def _open(self, case: Case, kept: Seen) -> bool:
        workflow = self.workflow
        return (
            request_mark(workflow, case) not in kept.requests
            and group_mark(workflow, case) not in kept.groups
            and not self.is_reserved(workflow.group_of(case))
        )

    def open_items(
        self, purpose: Purpose, lived: Sequence[Lived] | None = None
    ) -> tuple[list[tuple[Expertise, frozenset[str]]], bool]:
        """What the library allows for this, each with the marks of the live requests that it is
        about. What would give away a test is left out: items about a request that is kept for one,
        now or later, and items that quote a sealed test.

        Whether a request is kept shows only once its result is in. Until then an item about it
        waits, and the second value says if there are any."""
        evaluator, kept = self.session("evaluator"), self.exams.kept(self.workflow)
        about = {one.record_id: one.task_id for one in evaluator.all(Correction)}
        about |= {one.record_id: one.task_id for one in evaluator.all(Event)}
        said = {one.record_id: one for one in evaluator.all(Expertise)}
        cases = {
            one.task.record_id: one.worked.case if one.worked else one.awaits
            for one in (self.lived() if lived is None else lived)
        }

        def tasks(item: Expertise, seen: frozenset[str] = frozenset()) -> set[str]:
            found = set()
            for link in item.sources:
                name = link.record_id
                if link.record_type == "expertise":
                    if name in said and name not in seen:
                        found |= tasks(said[name], seen | {name})
                else:
                    found.add(about.get(name, name))
            return found

        found, waiting = [], False
        for item in self.library(purpose):
            known = [cases.get(task) for task in tasks(item)]
            behind = [case for case in known if case is not None]
            if not all(self._open(case, kept) for case in behind) or self.exams.shows(_words(item)):
                continue
            if len(behind) < len(known):
                waiting = True
                continue
            same = (marks(self.workflow, case) for case in behind)
            found.append((item, frozenset[str]().union(*same)))
        return found, waiting

    def memory(self) -> Memory:
        """What a model may look up at this moment: the corrected requests, and the library. It is
        put together again after every correction, withdrawal and change of the library."""
        with self._recalling:
            session = self.session("evaluator")
            now, since = session.position(), self._memory_to
            kinds: tuple[type[Record], ...] = Revocation, Expertise, StatusChange
            if self.plan.remember_requests:
                kinds = (*kinds, Correction)
            if self._waiting:
                kinds = (*kinds, Outcome, Correction)
            # A new test may be about something that was open before.
            tests = self.exams.names()
            if (
                self._memory is None
                or tests != self._memory_tests
                or any(session.all(kind, after=since) for kind in kinds)
            ):
                kept = self.exams.kept(self.workflow)
                lived = self.lived()
                worked = [
                    one.worked
                    for one in lived
                    if self.plan.remember_requests
                    and one.worked
                    and not one.outcome.success
                    and self.free(one.worked, kept)
                ]
                # A test that is made later must not ask what was shown.
                self.remember(self.learned().and_also(self.workflow, [w.case for w in worked]))
                entries = from_work(self.workflow, worked)
                items, self._waiting = self.open_items(Purpose.LOOK_UP, lived)
                entries += from_library(items)
                self._memory_tests = tests
                self._memory = Memory(entries, self.plan.memory)
            self._memory_to = now
            return self._memory

    def withdrawn(self) -> frozenset[str]:
        """The tasks whose permission was taken back, up to this moment, and the library items on
        which nothing may rest any more."""
        revoked = frozenset(r.task_id for r in self.session("reader").all(Revocation))
        return revoked | stopped(self.session("evaluator"))

    def learned_from(self, model: str) -> frozenset[str]:
        """The tasks and library items behind a model, by its digest."""
        return learned_from(self.session("evaluator"), model)

    def is_reserved(self, group: str) -> bool:
        return reserved(group, self.plan.reserved_share, self.name)

    def look(self) -> Reading:
        """Does recent work by the model in use show a lasting problem?"""
        active = self.in_use()

        def by(task: Task) -> str:
            return "in_use" if self.handled(task.record_id, active) else "earlier_model"

        specs = {self.spec.version: self.spec.digest()}
        reader, family = self.session("reader"), self.spec.task_family
        observation = self.plan.observation
        windows = observe(reader, self.now(), observation, specs, by, family=family)
        ours = [window for window in windows if window.cohort == "in_use"]
        found = detect(ours, self.spec.digest(), self.plan.trigger)
        # What an earlier cycle has dealt with is no new alarm.
        earlier = self.journal.history(self.name)
        serious = self._serious_errors(active, earlier[-1].frozen.cutoff if earlier else 0)
        if serious and active == self.original:
            # There is nothing to go back to, so the way out is a better model.
            alarm = Trigger(cohort="in_use", miss_rate=0, reason=f"serious errors: {serious[0]}")
            found = found.model_copy(update={"triggers": (alarm, *found.triggers)})
        return found

    def handled(self, task_id: str, bundle: str) -> bool:
        """Whether this bundle had a part in the task. Work from before there was a router counts as
        done by whatever is in use."""
        served = self.router.served_by(task_id)
        return bundle in served or not served

    def outcomes(self, after: int = 0) -> dict[str, Outcome]:
        """The latest trusted result of each live task of this workflow."""
        reader, sources = self.session("reader"), self.plan.observation
        found = [
            outcome
            for outcome in reader.all(Outcome, after=after)
            if outcome.provenance.source in sources.outcome_sources
        ]
        with self._deciding:
            # Tasks come before their outcomes, and other workflows may share the ledger.
            now = reader.position()
            self._ours |= {
                task.record_id
                for task in reader.all(Task, after=self._tasks_to)
                if task.task_family == self.spec.task_family
                and task.provenance.source in sources.task_sources
            }
            self._tasks_to = now
        return {outcome.task_id: outcome for outcome in found if outcome.task_id in self._ours}

    def _serious_errors(self, bundle: str, after: int = 0) -> list[str]:
        critical = set(self.acceptance.unacceptable_errors)
        return [
            f"{', '.join(sorted(serious))} on {task_id}"
            for task_id, outcome in self.outcomes(after).items()
            if (serious := critical & set(self.errors_in(outcome)))
            and bundle in self.router.served_by(task_id)
        ]

    def errors_in(self, outcome: Outcome) -> tuple[str, ...]:
        """The errors that the source system found, by the names of the pass marks where they differ
        only in case, spaces or punctuation."""
        told = outcome.details.get("errors") or []
        names = {near_key(name): name for name in self.acceptance.unacceptable_errors}
        found = [str(error) for error in (told if isinstance(told, list) else [told])]
        return tuple(names.get(near_key(error), error) for error in found)

    def unknown_errors(self) -> dict[str, str]:
        """Errors that the pass marks do not name, each with a task it happened on."""
        known = set(self.acceptance.unacceptable_errors)
        return {
            error: task_id
            for task_id, outcome in self.outcomes().items()
            for error in self.errors_in(outcome)
            if error not in known
        }

    def serious_errors(self, active: str) -> dict[str, str]:
        """Every request that ended in a serious error, whoever handled it, and what happened.

        active is the bundle that was in use when someone looked."""
        critical = set(self.acceptance.unacceptable_errors)
        return {
            task_id: f"{', '.join(sorted(serious))} on {task_id}, by "
            + ("the model in use" if self.handled(task_id, active) else "another model")
            for task_id, outcome in self.outcomes().items()
            if (serious := critical & set(self.errors_in(outcome)))
        }

    def tell(self, rollout: Rollout, after: int) -> None:
        """Tell a rollout how the work it shared out has ended so far."""
        for task_id, outcome in self.outcomes(after).items():
            if self.router.begun_in_rollout(task_id):
                served = self.router.served_by(task_id)
                candidate = rollout.candidate in served
                bundle = rollout.candidate if candidate else rollout.incumbent
                rollout.report_outcome(task_id, bundle, self.errors_in(outcome), outcome.success)

    def watch(self) -> str | None:
        """Take the model in use out of use after a serious error, however long ago it was
        promoted. Returns the reason. Safe to call at any time, also during a cycle."""
        with self._releasing:
            active = self.in_use()
            serious = self._serious_errors(active)
            if not serious or active == self.original:
                return None
            if self.router.rollout is not None:
                # Its incumbent is about to go, so there is nothing left to compare with.
                self.router.rollout.cancel("the model in use made a serious error")
            withdraw(self.session("releaser"), self.acceptance, self.original, serious[0])
            return serious[0]

    def recover(self) -> None:
        """A rollout that a crash cut short is withdrawn, because what it had seen is lost."""
        recover(self.session("releaser"), self.acceptance, self.original)

    def released(self) -> frozenset[str]:
        """The names of every model that was ever promoted."""
        known = {bundle.digest() for bundle in self.bundles()}
        return frozenset(
            self.model_in(release.model)
            for release in self.session("releaser").all(Release)
            if release.decision is ReleaseDecision.PROMOTE and release.model in known
        )

    def affected(self, task_id: str) -> Affected:
        return affected_by(self.session("evaluator"), task_id)

    def impact(self, expertise_id: str) -> Impact:
        """Everything that depends on an item of the library, the model in use included."""
        active = self.find_bundle(self.in_use()).model.digest()
        return impact_of(self.session("evaluator"), expertise_id, [active])

    # Cycles

    def policies(self) -> dict[str, str]:
        return {
            "access": self.access.digest(),
            "acceptance": self.acceptance.digest(),
            "task": self.spec.digest(),
            "trials": self.plan.trials.digest(),
            "base": self.base.digest(),
        }

    def freeze(self, trigger: str) -> Frozen:
        """The same evidence always gives the same cycle, also after a restart."""
        return Frozen(
            workflow=self.name,
            parent=self.in_use(),
            cutoff=self.session("reader").position(),
            outcomes=len(self.outcomes()),
            trigger=trigger,
            policies=self.policies(),
        )

    def run(self, frozen: Frozen, steps: Work, maximum_compute: float) -> Cycle:
        policy = AutonomyPolicy(
            workflow=self.name,
            pace=self.plan.pace,
            maximum_compute=maximum_compute,
            holdouts=self.ready_exams(),
            approved_by=self.acceptance.approved_by or "nobody",
        )
        marks = self.acceptance.model_dump(
            mode="json",
            include={"minimum_gain", "minimum_cases", "maximum_unacceptable_rate"}
            | {"maximum_slice_loss", "maximum_latency_ms", "maximum_invalid_output_rate"},
        )
        about = {
            "cycle": frozen.cycle_id,
            "trigger": frozen.trigger,
            "limit": maximum_compute,
            "marks": marks,
            # For the command that stops it.
            "journal": str((self.folder / "journal.sqlite").resolve()),
        }

        def watched() -> AbstractContextManager[Any]:
            return live.leading(self.sheets, self.name, base=self.base.source, **about)

        return run_cycle(self.journal, frozen, steps, policy, self.acceptance, watched=watched)

    # Tests

    @property
    def _learned(self) -> Path:
        return self.folder / f"{self.name}-learned.json"

    def learned(self) -> Seen:
        path = self._learned
        return Seen.model_validate_json(path.read_text()) if path.exists() else Seen()

    def remember(self, seen: Seen) -> None:
        unfinished = self._learned.with_suffix(".part")
        unfinished.write_text(seen.model_dump_json())
        unfinished.replace(self._learned)

    @property
    def _used(self) -> Path:
        return self.folder / f"{self.name}-used-tests.json"

    def spent(self) -> Spent:
        used = json.loads(self._used.read_text()) if self._used.exists() else {}
        tests = {name: Seen.model_validate(asked) for name, asked in used.items()}
        return Spent(tests, self.withdrawn())

    def spend(self, name: str) -> None:
        """Remember what a test asks, before it is used."""
        used = json.loads(self._used.read_text()) if self._used.exists() else {}
        used[name] = self.exams.asks(name, self.workflow).model_dump(mode="json")
        unfinished = self._used.with_suffix(".part")
        unfinished.write_text(json.dumps(used))
        unfinished.replace(self._used)

    def usable(self, name: str) -> dict[str, tuple[Case, ...]]:
        return self.exams.usable(name, self.workflow, self.learned(), self.spent())

    def exam_problems(self, name: str) -> tuple[str, ...]:
        cases, groups = self.acceptance.minimum_cases, self.plan.minimum_groups
        return self.exams.problems(name, self.workflow, self.learned(), cases, groups, self.spent())

    def ready_exams(self) -> tuple[str, ...]:
        """The tests that would prove enough, whether used before or not."""
        return tuple(name for name in self.exams.names() if not self.exam_problems(name))

    def exams_left(self) -> int:
        """How many more cycles they are enough for. Using a test also uses up its sentences in any
        other."""
        spent, left = self.spent(), 0
        cases, groups = self.acceptance.minimum_cases, self.plan.minimum_groups
        for name in self.ready_exams():
            if name in self.journal.used_holdouts():
                continue
            about = name, self.workflow, self.learned(), cases, groups, spent
            if not self.exams.problems(*about):
                left += 1
                asked = self.exams.asks(name, self.workflow)
                spent = Spent({**spent.tests, name: asked}, spent.withdrawn)
        return left

    def awaiting_correction(self) -> int:
        """Failed requests that are kept for a test and that no expert has corrected yet."""
        return sum(
            one.awaits is not None and self.is_reserved(self.workflow.group_of(one.awaits))
            for one in self.lived()
        )

    def make_exam(self) -> str | None:
        """Turn the reserved live requests into a test, once there are enough of them.

        Not while failures wait for a correction. A test without them holds only what the model in
        use can do already, so that no other could show a gain. Work with rubrics is only written
        down for some requests, mostly failed ones, so a person has to put its tests together.
        """
        if self.workflow.by_rubric or self.awaiting_correction():
            return None
        used = self.exams.kept(self.workflow).requests | self.learned().requests
        known = self.learned().and_also(
            self.workflow, [c for cases in self.exams.validation.sets.values() for c in cases]
        )
        cases, requests, origins = [], set(used), {}
        for spent in self.spent().tests.values():
            requests |= spent.requests
            known |= spent
        for one in self.lived():
            if one.worked is None:
                continue
            case, request = one.worked.case, request_mark(self.workflow, one.worked.case)
            new = group_mark(self.workflow, case) not in known.groups and request not in requests
            if new and self.is_reserved(self.workflow.group_of(case)):
                requests.add(request)
                cases.append(case)
                origins[case.case_id] = one.task.record_id
        enough = len({self.workflow.group_of(case) for case in cases}) >= self.plan.minimum_groups
        if len(cases) < self.acceptance.minimum_cases or not enough:
            return None
        name = f"live-{digest_of([case.case_id for case in cases])[7:19]}"
        sets = CaseSets(
            written_by="live_work",
            sets={"live": tuple(cases)},
            unfamiliar=("live",),
            origins=origins,
        )
        self.exams.add(name, sets)
        return name

    # Jobs

    def measured(
        self, model: str, sets: Sets, permit: Permit | None = None
    ) -> tuple[list[CaseScore], list[Receipt], float]:
        """Scored here, from the receipts alone. Each model does each set once."""
        known = digest_of(
            {n: [c.model_dump(mode="json") for c in cases] for n, cases in sets.items()}
        )
        key = f"measure/{self.work}/{model}/{'+'.join(sets)}/{known[7:19]}"
        about: tuple[Any, ...] = self.work, model, sets
        if self.plan.memory:
            # As in live work.
            memory, texts = self.memory(), {opening(c) for cases in sets.values() for c in cases}
            notes = {text: memory.recall(text).text for text in sorted(texts)}
            key, about = f"{key}/{digest_of(notes)[7:19]}", (*about, notes)
        found = self._result(key, lambda: self.platform.measure(key, *about), permit)
        receipts = [
            Receipt.model_validate_json(line) for name in sets for line in found[name]["receipts"]
        ]
        if [r.case_id for r in receipts] != [c.case_id for cases in sets.values() for c in cases]:
            # A missing attempt might be the one that went wrong.
            raise ContractError("missing_receipts", f"{key} does not cover every case once")
        slowest = max(found[name]["ms"] for name in sets)
        scores = grade_all(self.workflow.grader, receipts)
        # Only how many were right. What a test asks is never shown.
        right = sum(score.success and not score.errors for score in scores)
        errors = sum(bool(score.errors) for score in scores)
        live.thing("job", key, cases=len(scores), right=right, serious_errors=errors)
        return scores, receipts, slowest

    def ask(self, asked: Asked, permit: Permit | None = None) -> tuple[list[Receipt], float]:
        """A model's attempts, and the seconds they took."""
        key = f"attempt/{asked.model}/{asked.digest()[7:19]}"
        found = self._result(key, lambda: self.platform.attempt(key, asked), permit)
        receipts = [Receipt.model_validate_json(line) for line in found["receipts"]]
        return receipts, float(found["seconds"])

    def question(self, questions: Questions, permit: Permit | None = None) -> list[dict[str, Any]]:
        key = f"question/{questions.model}/{questions.digest()[7:19]}"
        found = self._result(key, lambda: self.platform.question(key, questions), permit)
        return list(found)

    def teach(self, key: str, start: Callable[[], Any], permit: Permit | None = None) -> Any:
        return self._result(key, start, permit)

    def _result(self, key: str, start: Callable[[], Any], permit: Permit | None) -> Any:
        """Every job starts here, so none starts after someone said stop."""
        allowed = permit or Always()

        def begin() -> Any:
            allowed.require()
            return start()

        trial = live.doing.get()
        live.thing("job", key, state="running", **({"trial": trial} if trial else {}))
        try:
            found = self.book.result(
                key, begin, self.platform.attach, lambda call: self.platform.wait(call, allowed)
            )
        except Exception as problem:
            if live.asks_sealed(key):
                live.sealed(problem)
            live.thing("job", key, state="failed", problem=live.told(problem, str(problem)))
            raise
        live.thing("job", key, state="done")
        return found


def _words(item: Expertise) -> list[str]:
    """Everything an item says."""
    known = [f"{name}: {value}" for name, value in item.known.items()]
    return [item.statement, item.reason, item.case, *item.exceptions, *known]
