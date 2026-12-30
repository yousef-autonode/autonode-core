"""The whole loop at a customer whose systems, agent and model server are separate services.

Only the models and the experts are scripted. Everything between them is what would run for real:
the agent talks to the gateway over HTTP, the gateway to the door, and the ledger is filled by the
capture and a connector that reads the desk's own tables.
"""

import json
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from desk import Desk, ToolRefused, call_desk, running
from laptop import BASE, DRILL, ONCE, SIZES, Laptop, careless_everywhere

from autonode_core.capture import Capture, Collector, Gateway, Observer, SourceOutcome
from autonode_core.continual import Ending
from autonode_core.contracts import CorrectedStep, Provenance, Task
from autonode_core.environments import (
    Case,
    Finish,
    ToolResult,
    ToolStatus,
    View,
    run_attempt,
)
from autonode_core.environments.runner import Step
from autonode_core.loop import Deployment, Door, Intake, Service
from autonode_core.models import ChatServer, Decoding, ModelAgent
from autonode_core.policy import AccessPolicy
from autonode_testbench.full_cycle import Calendar, plan
from autonode_testbench.helpdesk import correction, expert, generate_cases
from autonode_testbench.wording import PRACTICE
from autonode_testbench.workplace import WORKFLOWS

SYSTEMS = Provenance(source="simulator", producer="desk_connector")
EXPERTS = Provenance(source="expert_desk", producer="supervisor")


def requests(seed: int) -> list[Case]:
    """One per person, because the desk's records are shared and last."""
    found = generate_cases(seed, 100, PRACTICE)
    return list({case.family: case for case in found}.values())


class Customer:
    """An application with an agent of its own. It knows nothing of the loop."""

    def __init__(self, folder: Path, gpu: Laptop, policy: AccessPolicy, exams: Path) -> None:
        self.calendar = Calendar(folder)
        self.stack = ExitStack()
        self.more = iter(range(7000, 7020))
        self.deployment = Deployment(
            folder,
            gpu,
            "helpdesk",
            WORKFLOWS["helpdesk"],
            policy,
            DRILL,
            BASE,
            {"vllm": "0.35.0"},
            plan(ONCE, **SIZES),
            exams,
            now=self.calendar.now,
            wait=lambda: self.work(next(self.more)),
        )
        self.intake = Intake(self.deployment, SYSTEMS, EXPERTS)
        self.collector = Collector(
            folder / "spool", lambda: self.deployment.session("reader"), retry_seconds=0.05
        )
        self.stack.callback(self.collector.close, 1)
        capture = Capture(self.collector, policy, SYSTEMS)
        self.observer = Observer(capture)
        door = Door(("127.0.0.1", 0), self.deployment.router, Decoding())
        inside = self.stack.enter_context(running(door))
        gateway = Gateway(("127.0.0.1", 0), inside, capture, forward_task=True)
        self.model_url = self.stack.enter_context(running(gateway))

    def day(self, seed: int) -> None:
        self.work(seed)
        self.calendar.next_day()

    def work(self, seed: int) -> None:
        cases = requests(seed)
        desk = Desk(cases)
        with running(desk) as url:
            before = {case.case_id: tables(desk, case) for case in cases}
            with ThreadPoolExecutor(16) as pool:
                list(pool.map(lambda case: self.handle(case, url), cases))
            assert self.collector.settle(20), self.collector.counts
            after = {case.case_id: tables(desk, case) for case in cases}
        # What follows is the connector, which reads the desk and not our records.
        results = []
        for case in cases:
            ref, wanted = str(case.inputs["request_id"]), case.expected_state
            good, errors = after[case.case_id] == wanted, []
            for key, person in after[case.case_id]["people"].items():
                was = before[case.case_id]["people"][key]
                if person != was and wanted["people"][key] == was:  # type: ignore[index,call-overload]
                    errors.append("unauthorised_change")
            self.intake.states(ref, before[case.case_id], after[case.case_id])
            details: dict[str, Any] = {"errors": errors} if errors else {}
            results.append(
                SourceOutcome(
                    source_ref=ref, success=good, details=details, observed_at=self.calendar.now()
                )
            )
            if not good:
                self.correct(ref, case)
        found = self.intake.outcomes(results)
        assert not found.not_captured

    def correct(self, ref: str, case: Case) -> None:
        workflow = WORKFLOWS["helpdesk"]
        quiet = case.model_copy(update={"faults": {}})
        done = run_attempt(workflow.spec, workflow.simulator, quiet, expert(case)).receipt
        steps = [
            CorrectedStep(tool=s.action.tool, arguments=s.action.arguments) for s in done.steps
        ]
        message = done.final_message or ""
        for _ in range(2):  # a connector may repeat itself
            self.intake.correction(ref, "supervisor_1", steps, message, correction(case))

    def handle(self, case: Case, desk_url: str) -> None:
        spec, now, ref = WORKFLOWS["helpdesk"].spec, self.calendar.now(), case.inputs["request_id"]
        task = self.observer.task(spec, str(ref), case.inputs, now, now + timedelta(hours=1))
        attempt = task.attempt()
        engine = ChatServer(self.model_url, "whatever", headers=attempt.model_headers)
        brain, history = ModelAgent(engine, Decoding()), []
        for _ in range(12):
            action = brain(View(spec.public_view(), case.inputs, tuple(history)))
            if isinstance(action, Finish):
                attempt.end("finished")
                return
            status, result = ToolStatus.OK, None
            try:
                result = attempt.tool(
                    action.tool,
                    action.arguments,
                    lambda a=action: call_desk(desk_url, str(ref), a.tool, a.arguments),  # type: ignore[misc]
                )
            except TimeoutError:
                status = ToolStatus.TIMEOUT
            except ToolRefused as refused:
                status, result = ToolStatus.ERROR, str(refused)
            history.append(Step(action=action, result=ToolResult(status=status, result=result)))
        attempt.end("too_many_steps")


def tables(desk: Desk, case: Case) -> Any:
    state: Any = case.initial_state
    return {
        "people": {key: desk.person(key) for key in state["people"]},
        "requests": {key: desk.request_row(key) for key in state["requests"]},
    }


@pytest.fixture
def customer(
    tmp_path: Path, gpu: Laptop, policy: AccessPolicy, exams: Path
) -> Iterator[Callable[..., Customer]]:
    made: list[Customer] = []

    def make() -> Customer:
        made.append(Customer(tmp_path, gpu, policy, exams))
        return made[-1]

    yield make
    for one in made:
        one.stack.close()


def test_live_work_leads_to_a_better_model_and_a_serious_error_takes_it_back(
    customer: Callable[..., Customer], gpu: Laptop
) -> None:
    one = customer()
    there, service = one.deployment, Service(one.deployment)
    one.day(701)
    one.day(702)
    lived = there.lived()
    repeated = [r for r in lived if r.receipt is not None]
    assert len(lived) > 100 and len(repeated) > 0.95 * len(lived), [r.skipped for r in lived]
    assert sum(r.worked is not None for r in lived) > 0.9 * len(lived)

    ended = service.tick()
    assert ended is not None and ended.ending is Ending.PROMOTE, ended
    promoted = there.in_use()
    assert promoted != there.original
    gathered = json.loads((there.folder / "helpdesk-gathered.json").read_text())
    assert gathered["worked"] > 90

    # The new model handles the work, and does it well.
    one.day(703)
    refs = {str(case.inputs["request_id"]) for case in requests(703)}
    tasks = [t for t in there.session("reader").all(Task) if t.source_ref in refs]
    assert {there.router.served_by(t.record_id) for t in tasks} == {(promoted,)}
    results = there.outcomes()
    assert all(results[task.record_id].success for task in tasks)
    assert service.tick() is None and there.in_use() == promoted

    # Much later it goes wrong once in a way that may never happen.
    there.engine_of(promoted).agent = careless_everywhere  # type: ignore[attr-defined]
    one.day(704)
    service.watch()
    assert there.in_use() == there.original
    assert "unauthorised_change" in service.notices()[-1].text
