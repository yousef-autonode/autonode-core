"""Capture on a service that runs by itself: another process boundary, database and log."""

import http.client
import json
import sqlite3
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import PROVENANCE
from desk import Desk, ModelServer, ToolRefused, call_desk, running

from autonode_core.capture import (
    Attempt,
    Capture,
    Collector,
    Gateway,
    Observer,
    SourceAction,
    SourceOutcome,
    check_actions,
    reconcile_outcomes,
    reconstruct,
)
from autonode_core.contracts import Event, EventKind, Outcome, Split, Task
from autonode_core.contracts.base import digest_of
from autonode_core.data import Row, RowStore, SplitPlan, build_datasets
from autonode_core.environments import (
    Case,
    Finish,
    ToolResult,
    ToolStatus,
    View,
)
from autonode_core.environments.replay import verify_simulator
from autonode_core.environments.runner import AttemptStatus, Receipt, Step
from autonode_core.errors import AutoNodeError
from autonode_core.models import ChatServer, Decoding, EngineError, ModelAgent
from autonode_core.policy import AccessPolicy, Use
from autonode_core.store import Ledger, Session
from autonode_core.training import demonstration
from autonode_testbench.helpdesk import (
    HelpdeskSimulator,
    careful_agent,
    generate_cases,
    hasty_agent,
    task_spec,
)

SPEC = task_spec()
FAMILY = SPEC.task_family
CASES = generate_cases(1, 30)
STALLING = next(c for c in CASES if c.faults.get("order_item") == "timeout_after_effect")
CHANGING = frozenset({"update_record", "order_item", "close_request"})
START = datetime(2026, 12, 28, 9, tzinfo=UTC)
KEEP = frozenset({Use.COLLECT, Use.STORE})
MODEL_FIELDS = (
    *("model_request.model", "model_request.sampling", "model_request.served_bundle"),
    *("model_response.tool_calls", "model_response.finish_reason", "model_response.latency_ms"),
    *("model_response.token_ids", "model_response.prompt_token_ids", "model_response.logprobs"),
    *("model_response.prompt_tokens", "model_response.completion_tokens"),
    *("handoff.to", "handoff.why"),
)


@pytest.fixture
def policy(policy: AccessPolicy) -> AccessPolicy:
    more = {f"event.{name}": KEEP for name in MODEL_FIELDS}
    return policy.model_copy(update={"grants": {**policy.grants, **more}})


@dataclass
class Live:
    """A customer's application with the capture built in."""

    ledger: Ledger
    policy: AccessPolicy
    desk: Desk
    desk_url: str
    model: ModelServer
    model_url: str
    gateway_url: str
    collector: Collector
    observer: Observer

    def session(self, name: str) -> Session:
        who = next(i for i in self.policy.identities if i.name == name)
        return self.ledger.session(self.policy, who)

    def engine(self, attempt: Attempt) -> ChatServer:
        return ChatServer(self.gateway_url, "m", headers=attempt.model_headers)

    def handle(self, case: Case, agent: Any = careful_agent) -> Attempt:
        """One request, worked on by an agent that calls the desk's own service."""
        self.model.model.agent = agent
        request = str(case.inputs["request_id"])
        due = START + timedelta(hours=1)
        attempt = self.observer.task(SPEC, request, case.inputs, START, due).attempt()
        brain, history = ModelAgent(self.engine(attempt), Decoding()), []
        for _ in range(20):
            action = brain(View(SPEC.public_view(), case.inputs, tuple(history)))
            if isinstance(action, Finish):
                attempt.end("finished")
                return attempt
            status, result = ToolStatus.OK, None
            try:
                result = attempt.tool(
                    action.tool,
                    action.arguments,
                    lambda a=action: call_desk(self.desk_url, request, a.tool, a.arguments),  # type: ignore[misc]
                )
            except TimeoutError:
                status = ToolStatus.TIMEOUT
            except ToolRefused as refused:
                status, result = ToolStatus.ERROR, str(refused)
            history.append(Step(action=action, result=ToolResult(status=status, result=result)))
        raise AssertionError("the agent never finished")

    def settle(self) -> None:
        assert self.collector.settle(20), self.collector.counts

    def outcomes(self, cases: list[Case]) -> list[SourceOutcome]:
        """The desk's supervisor looks at the desk's own tables, not at anything we recorded."""
        found = []
        for case in cases:
            wanted: Any = case.expected_state
            good = all(self.desk.person(k) == v for k, v in wanted["people"].items())
            good &= all(self.desk.request_row(k) == v for k, v in wanted["requests"].items())
            ref = str(case.inputs["request_id"])
            found.append(SourceOutcome(source_ref=ref, success=good, observed_at=START))
        return found

    def actions(self) -> list[SourceAction]:
        rows = self.desk.db.execute("SELECT request, tool, arguments FROM log")
        return [SourceAction(source_ref=r, tool=t, arguments=json.loads(a)) for r, t, a in rows]


def lone_cases(count: int) -> list[Case]:
    """One case per person, because the desk's state is shared and lasts."""
    return list({case.family: case for case in reversed(CASES)}.values())[:count]


@pytest.fixture
def live(ledger: Ledger, policy: AccessPolicy, tmp_path: Path) -> Iterator[Live]:
    with ExitStack() as stack:
        desk, model = Desk(CASES), ModelServer(careful_agent)
        desk_url, model_url = (stack.enter_context(running(s)) for s in (desk, model))
        reader = next(i for i in policy.identities if i.role == "reader")
        collector = Collector(
            tmp_path / "spool", lambda: ledger.session(policy, reader), retry_seconds=0.05
        )
        stack.callback(collector.close, 1)
        capture = Capture(collector, policy, PROVENANCE)
        gateway = Gateway(("127.0.0.1", 0), model_url, capture, {"served_bundle": "sha256:1"})
        url = stack.enter_context(running(gateway))
        yield Live(
            ledger, policy, desk, desk_url, model, model_url, url, collector, Observer(capture)
        )


def test_live_work_is_rebuilt_and_agrees_with_the_source(live: Live, tmp_path: Path) -> None:
    cases = lone_cases(12)
    if STALLING.case_id not in {c.case_id for c in cases}:
        cases = [c for c in cases if c.family != STALLING.family] + [STALLING]
    for case in cases:
        live.handle(case)
    live.settle()
    reader, curator = live.session("capture"), live.session("curator")
    refs = [str(c.inputs["request_id"]) for c in cases]
    now = START + timedelta(hours=2)

    empty = reconcile_outcomes(reader, FAMILY, [], PROVENANCE, now, refs)
    assert (empty.share, sorted(empty.overdue)) == (1.0, sorted(refs))
    found = reconcile_outcomes(reader, FAMILY, live.outcomes(cases), PROVENANCE, now, refs)
    assert (found.added, found.not_captured, found.unknown_to_source) == (len(cases), [], [])
    checked = check_actions(reader, FAMILY, live.actions(), CHANGING)
    assert checked.matched and checked.took_effect
    assert not checked.unrecorded and not checked.unconfirmed

    tasks = reader.all(Task)
    for task in tasks:
        rebuilt = reconstruct(curator, task.record_id)
        assert rebuilt.trainable, rebuilt.problems
        assert rebuilt.outcome and rebuilt.outcome.success
    built = build_datasets(
        curator,
        RowStore(tmp_path / "rows"),
        [t.record_id for t in tasks],
        {},
        ("message",),
        SplitPlan(salt="x", shares={Split.TRAIN: 1.0}),
        PROVENANCE,
    )
    rows = RowStore(tmp_path / "rows").load(curator, built.datasets[Split.TRAIN].record_id)
    assert set(built.excluded.values()) <= {"duplicate"}
    assert len(rows) == len(cases) - len(built.excluded) >= 10
    # A model's own metadata was kept but not granted for training, so it is not in the rows.
    assert "token_ids" not in json.dumps([row.fields for row in rows])
    assert demonstration(SPEC, rows[0]).messages[-1]["role"] == "assistant"


def test_what_the_model_did_is_recorded_exactly(live: Live) -> None:
    attempt = live.handle(STALLING)
    live.settle()
    events = live.session("capture").all(Event)
    assert [e.sequence for e in sorted(events, key=lambda e: e.sequence)] == list(
        range(len(events))
    )
    requests = [e for e in events if e.kind is EventKind.MODEL_REQUEST]
    replies = [e for e in events if e.kind is EventKind.MODEL_RESPONSE]
    assert len(requests) == len(replies) == len(live.model.received)
    assert requests[0].payload["served_bundle"] == "sha256:1"
    assert replies[0].payload["token_ids"] == [7, 8, 9]
    assert replies[0].payload["logprobs"] == [-0.5] * 3
    assert replies[0].payload["prompt_token_ids"] == [1, 2, 3, 4, 5]
    everything = json.dumps([e.payload for e in events])
    assert "hidden thought" not in everything and "messages" not in everything
    assert live.collector.counts["withheld:event.model_request.messages"] == len(requests)
    # The server learns nothing of the capture, and the agent sees nothing extra.
    headers, _ = live.model.received[0]
    assert not [name for name in headers if name.lower().startswith("x-autonode")]
    assert {k.lower(): v for k, v in headers.items()}["traceparent"].startswith("00-")
    body = json.dumps({"messages": requests_of(live), "tools": []}).encode()
    marks = {"Content-Type": "application/json", **attempt.model_headers()}
    asked = urllib.request.Request(live.gateway_url + "/v1/chat/completions", body, marks)
    answer = json.load(urllib.request.urlopen(asked))
    assert "prompt_token_ids" not in answer
    assert not {"token_ids", "logprobs"} & answer["choices"][0].keys()


def requests_of(live: Live) -> Any:
    return live.model.received[0][1]["messages"]


def test_the_same_request_tried_again_is_one_task(live: Live) -> None:
    case = lone_cases(1)[0]
    live.handle(case)
    live.handle(case)
    live.settle()
    reader = live.session("capture")
    [task] = reader.all(Task)
    assert live.collector.counts["duplicates"] == 1
    assert len(reconstruct(live.session("curator"), task.record_id).attempts) == 2


def test_a_corrected_and_a_late_outcome(live: Live) -> None:
    case = lone_cases(1)[0]
    live.handle(case)
    live.settle()
    reader = live.session("capture")
    [right] = live.outcomes([case])
    wrong = right.model_copy(update={"success": False})
    late = right.model_copy(update={"observed_at": START + timedelta(days=3)})

    def feed(outcome: SourceOutcome) -> tuple[int, int, int]:
        found = reconcile_outcomes(reader, FAMILY, [outcome], PROVENANCE, START)
        return found.added, found.corrected, found.late

    assert feed(wrong) == (1, 0, 0)
    assert feed(wrong) == (0, 0, 0)
    assert feed(late) == (0, 1, 1)
    first, second = reader.all(Outcome)
    assert second.supersedes == first.record_id and second.success


def test_work_and_changes_that_went_past_the_capture_are_found(live: Live) -> None:
    seen, unseen = lone_cases(2)
    live.handle(seen)
    live.settle()
    reader = live.session("capture")
    ref = str(unseen.inputs["request_id"])
    call_desk(live.desk_url, ref, "close_request", {"request_id": ref, "resolution": "done"})
    outcomes = live.outcomes([seen, unseen])
    found = reconcile_outcomes(reader, FAMILY, outcomes, PROVENANCE, START)
    assert found.not_captured == [ref] and found.share == 0.5
    assert check_actions(reader, FAMILY, live.actions(), CHANGING).unrecorded == [
        (ref, "close_request")
    ]
    checked = check_actions(reader, FAMILY, [], CHANGING)
    assert checked.unconfirmed and not checked.matched
    # Traffic without our marks still gets its answer, and is counted.
    engine = ChatServer(live.gateway_url, "m")
    engine.generate(requests_of(live), [], Decoding())
    assert live.collector.counts["unlinked_requests"] == 1


def test_a_missing_reply_or_subagent_prevents_training(live: Live) -> None:
    case = lone_cases(1)[0]
    reader, curator = live.session("capture"), live.session("curator")

    def problems(work: Callable[[Attempt], None], ref: str) -> tuple[str, ...]:
        inputs = {**case.inputs, "request_id": ref}
        task = live.observer.task(SPEC, ref, inputs, START, START + timedelta(hours=1))
        attempt = task.attempt()
        work(attempt)
        attempt.end("finished")
        live.settle()
        reconcile_outcomes(
            reader,
            FAMILY,
            [SourceOutcome(source_ref=ref, success=True, observed_at=START)],
            PROVENANCE,
            START,
        )
        found = reconstruct(curator, task.task_id)
        return tuple(p.split(": ")[-1] for p in found.problems)

    def complete(attempt: Attempt) -> None:
        child = attempt.subagent()
        child.tool("x", {}, lambda: 1)
        child.end("finished")

    def lost_request(attempt: Attempt) -> None:
        attempt.model_headers()

    def lost_child(attempt: Attempt) -> None:
        reserved = attempt._reserve()
        payload: Any = {"to": "nobody", "why": "subagent"}
        attempt._event(reserved, EventKind.HANDOFF, payload)

    def unfinished_child(attempt: Attempt) -> None:
        attempt.subagent().tool("x", {}, lambda: 1)

    def unanswered(attempt: Attempt) -> None:
        live.model.fail = 503
        with pytest.raises(EngineError):
            live.engine(attempt).generate([], [], Decoding())
        live.model.fail = 0

    def unrecordable(attempt: Attempt) -> None:
        attempt.tool("x", {}, lambda: object())

    assert problems(complete, "R-1") == ()
    assert problems(lost_request, "R-2") == ("missing events",)
    assert problems(lost_child, "R-3") == ("work was handed over without a record of it",)
    assert problems(unfinished_child, "R-4") == ("no recorded end",)
    assert problems(unanswered, "R-5") == ("contains partial events",)
    assert "missing events" in problems(unrecordable, "R-6")


def test_an_edited_context_is_a_new_attempt_linked_to_the_old(live: Live, tmp_path: Path) -> None:
    case = lone_cases(1)[0]
    task = live.observer.task(SPEC, "R-1", case.inputs, START, START + timedelta(hours=1))
    first = task.attempt()
    second = first.edited_context()
    second.tool("x", {}, lambda: 1)
    second.end("finished")
    first.end("finished")
    live.settle()
    reader, curator = live.session("capture"), live.session("curator")
    outcome = SourceOutcome(source_ref="R-1", success=True, observed_at=START)
    reconcile_outcomes(reader, FAMILY, [outcome], PROVENANCE, START)
    found = reconstruct(curator, task.task_id)
    assert found.trainable and list(found.tries) == [first.attempt_id]
    ends = [e for e in found.attempts[first.attempt_id] if e.kind is EventKind.ATTEMPT_END]
    assert [e.payload["status"] for e in ends] == ["continued"]
    start = found.attempts[second.attempt_id][0]
    assert start.parent_event_id == found.attempts[first.attempt_id][0].record_id
    plan = SplitPlan(salt="x", shares={Split.TRAIN: 1.0})
    built = build_datasets(
        curator, RowStore(tmp_path / "r"), [task.task_id], {}, ("message",), plan, PROVENANCE
    )
    assert built.excluded == {task.task_id: "several conversations"}


def test_a_stream_reaches_the_agent_and_a_cut_one_is_marked(live: Live) -> None:
    live.handle(lone_cases(1)[0])
    messages = requests_of(live)
    task = live.observer.task(
        SPEC, "R-1", {"request_id": "R-1", "message": "x"}, START, START + timedelta(hours=1)
    )
    good, cut = task.attempt(), task.attempt()
    *_, last = live.engine(good).stream(messages, [], Decoding())
    assert not isinstance(last, str) and last.calls
    live.model.cut_stream = True
    with pytest.raises(EngineError):
        list(live.engine(cut).stream(messages, [], Decoding()))
    live.settle()
    replies = {
        e.attempt_id: e
        for e in live.session("capture").events(task.task_id)
        if e.kind is EventKind.MODEL_RESPONSE
    }
    whole = replies[good.attempt_id]
    assert whole.complete and whole.payload["tool_calls"] == [
        {"id": "c", "name": n, "arguments": a} for n, a in last.calls
    ]
    assert replies[cut.attempt_id].complete is False


def test_a_credential_never_reaches_the_ledger_or_the_file(live: Live, tmp_path: Path) -> None:
    key = "ghp_" + "a1B2" * 9
    task = live.observer.task(
        SPEC, "R-1", {"request_id": "R-1", "message": key}, START, START + timedelta(hours=1)
    )
    attempt = task.attempt()
    attempt.tool("x", {"nested": [{"value": f"use {key} please"}]}, lambda: key)
    live.settle()
    assert live.collector.counts["credentials_removed"] == 3
    reader = live.session("capture")
    stored = [r.model_dump_json() for r in (*reader.all(Task), *reader.all(Event))]
    assert stored and key not in "".join(stored)
    assert "use [credential removed] please" in "".join(stored)
    assert all(key.encode() not in path.read_bytes() for path in tmp_path.glob("spool*"))


def test_the_simulator_is_checked_against_what_the_service_did(live: Live) -> None:
    """Both were written separately, so agreement means something."""
    cases = lone_cases(12)
    for case in cases:
        live.handle(case)
    live.settle()
    reader, curator = live.session("capture"), live.session("curator")
    by_ref = {t.source_ref: t for t in reader.all(Task)}
    recordings = []
    for case in cases:
        [events] = reconstruct(
            curator, by_ref[str(case.inputs["request_id"])].record_id
        ).tries.values()
        kinds = (EventKind.TOOL_CALL, EventKind.TOOL_RESULT)
        calls, results = ([e.payload for e in events if e.kind is kind] for kind in kinds)
        steps = tuple(
            Step.model_validate(
                {
                    "action": {"tool": c["tool_name"], "arguments": c["tool_args"]},
                    "result": {"status": r["status"], "result": r["result"]},
                }
            )
            for c, r in zip(calls, results, strict=True)
        )
        state: Any = case.initial_state
        after: Any = {
            "people": {key: live.desk.person(key) for key in state["people"]},
            "requests": {key: live.desk.request_row(key) for key in state["requests"]},
        }
        receipt = Receipt(
            case_id=case.case_id,
            family=case.family,
            slices=case.slices,
            environment="desk",
            spec_digest=SPEC.digest(),
            initial_digest=digest_of(state),
            steps=steps,
            final_message=None,
            status=AttemptStatus.FINISHED,
            final_state=after,
            expected_state=case.expected_state,
        )
        recordings.append((case.initial_state, receipt))
    found = verify_simulator(SPEC, HelpdeskSimulator(), recordings)
    assert found.calls["order_item"] and found.calls["close_request"]
    assert not found.unreliable_tools

    class Wrong(HelpdeskSimulator):
        def _order_item(self, state: Any, person_id: str, item: str) -> Any:
            return {"ordered": item}

    assert verify_simulator(SPEC, Wrong(), recordings).unreliable_tools


# Failures of the capture itself


def make_task(number: int) -> Task:
    return Task(
        record_id=f"task-{number}",
        scope_id="demo_customer",
        provenance=PROVENANCE,
        task_family=FAMILY,
        spec_version=1,
        source_ref=str(number),
        inputs={"message": "x"},
        decision_at=START,
        outcome_due_at=START + timedelta(hours=1),
    )


def make_event(number: int, sequence: int = 0) -> Event:
    return Event(
        scope_id="demo_customer",
        provenance=PROVENANCE,
        task_id=f"task-{number}",
        attempt_id="a",
        sequence=sequence,
        kind=EventKind.TOOL_CALL,
        occurred_at=START,
        payload={"tool_name": "x"},
        complete=True,
    )


def test_an_outage_delays_records_and_a_restart_keeps_them(reader: Session, tmp_path: Path) -> None:
    def down() -> Session:
        raise ConnectionError("no ledger")

    first = Collector(tmp_path / "spool", down, retry_seconds=0.01)
    slowest = 0.0
    for number in range(200):
        started = time.perf_counter()
        assert first.offer(make_task(number))
        slowest = max(slowest, time.perf_counter() - started)
    assert slowest < 0.05
    assert not first.settle(0.2)
    first.close(0.1)
    assert first.counts["store_failures"] and "dropped" not in first.counts
    assert not reader.all(Task)

    second = Collector(tmp_path / "spool", lambda: reader, retry_seconds=0.01)
    assert second.settle(10)
    second.close()
    assert len(reader.all(Task)) == 200


def test_records_from_two_processes_may_arrive_in_any_order(
    reader: Session, tmp_path: Path
) -> None:
    gateway = Collector(tmp_path / "one", lambda: reader, retry_seconds=0.01)
    gateway.offer(make_event(1))
    assert not gateway.settle(0.2)
    # Others are not held up by it.
    gateway.offer(make_task(2))
    gateway.offer(make_event(2))
    observer = Collector(tmp_path / "two", lambda: reader)
    observer.offer(make_task(1))
    assert observer.settle(5) and gateway.settle(5)
    assert gateway.counts["stored"] == 3
    observer.close()
    gateway.close()


def test_a_record_that_can_never_fit_is_given_up(reader: Session, tmp_path: Path) -> None:
    collector = Collector(
        tmp_path / "spool", lambda: reader, patience_seconds=0.1, retry_seconds=0.01
    )
    collector.offer(make_event(1))
    collector.offer(make_task(2).model_copy(update={"scope_id": "other"}))
    assert collector.settle(5)
    collector.close()
    refused = {k: v for k, v in collector.counts.items() if k.startswith("refused")}
    assert refused == {"refused:missing_reference": 1, "refused:cross_scope": 1}


def test_a_full_buffer_drops_and_counts(reader: Session, tmp_path: Path) -> None:
    def down() -> Session:
        raise ConnectionError("no ledger")

    collector = Collector(tmp_path / "spool", down, on_disk=10, retry_seconds=0.01)
    for number in range(50):
        collector.offer(make_task(number))
        time.sleep(0.001)
    time.sleep(0.2)
    collector.close(0.1)
    kept = sqlite3.connect(tmp_path / "spool").execute("SELECT COUNT(*) FROM waiting").fetchone()[0]
    assert kept == 10 and collector.counts["dropped"] == 40


def test_the_gateway_adds_little_time(live: Live) -> None:
    live.handle(lone_cases(1)[0])
    messages = requests_of(live)

    def median(url: str) -> float:
        engine, times = ChatServer(url, "m"), []
        for _ in range(60):
            started = time.perf_counter()
            engine.generate(messages, [], Decoding())
            times.append(time.perf_counter() - started)
        return sorted(times)[30]

    assert median(live.gateway_url) - median(live.model_url) < 0.02


def test_the_gateway_passes_other_paths_on_and_reports_a_dead_server(live: Live) -> None:
    with urllib.request.urlopen(live.gateway_url + "/v1/models") as answer:
        assert json.load(answer) == {"path": "/v1/models"}
    dead = Gateway(("127.0.0.1", 0), "http://127.0.0.1:9", live.observer._capture)
    with running(dead) as url:
        with pytest.raises(EngineError):
            ChatServer(url, "m").generate([], [], Decoding())
        connection = http.client.HTTPConnection(url.removeprefix("http://"))
        connection.putrequest("POST", "/v1/chat/completions")
        connection.endheaders()
        assert connection.getresponse().status == 411


def test_a_hasty_agent_is_recorded_as_it_was(live: Live) -> None:
    live.handle(STALLING, hasty_agent)
    live.settle()
    reader = live.session("capture")
    reconcile_outcomes(reader, FAMILY, live.outcomes([STALLING]), PROVENANCE, START)
    [task] = reader.all(Task)
    found = reconstruct(live.session("curator"), task.record_id)
    assert found.trainable and found.outcome and not found.outcome.success
    checked = check_actions(reader, FAMILY, live.actions(), CHANGING)
    assert (checked.timeouts, checked.took_effect, checked.unrecorded) == (1, 1, [])


def test_a_broken_ledger_connection_is_opened_again(reader: Session, tmp_path: Path) -> None:
    class Broken:
        def append(self, record: Any) -> Any:
            raise ConnectionError("lost")

    opened: list[Any] = [Broken(), reader]
    collector = Collector(tmp_path / "spool", lambda: opened.pop(0), retry_seconds=0.01)
    collector.offer(make_task(1))
    assert collector.settle(5)
    collector.close()
    assert collector.counts == {"offered": 1, "store_failures": 1, "stored": 1}


def test_a_field_must_be_allowed_for_storing_too(live: Live) -> None:
    grants = {**live.policy.grants, "input.message": frozenset({Use.COLLECT})}
    capture = Capture(live.collector, live.policy.model_copy(update={"grants": grants}), PROVENANCE)
    assert capture.permitted("input", {"message": "x", "request_id": "R"}) == {"request_id": "R"}


def test_a_request_without_a_reply_prevents_training(live: Live) -> None:
    due = START + timedelta(hours=1)
    task = live.observer.task(SPEC, "R-1", {"request_id": "R-1"}, START, due)
    attempt = task.attempt()
    for kind in (EventKind.MODEL_REQUEST, EventKind.HANDOFF):
        payload: Any = {"to": attempt.attempt_id, "why": "x"} if kind == "handoff" else {}
        attempt._event(attempt._reserve(), kind, payload)
    attempt.end("finished")
    live.settle()
    problems = reconstruct(live.session("curator"), task.task_id).problems
    assert any("a model request has no reply" in problem for problem in problems)


def test_reconciling_keeps_to_its_own_work_and_cleans_what_it_stores(
    ledger: Ledger, policy: AccessPolicy
) -> None:
    [who] = [i for i in policy.identities if i.role == "reader"]
    reader = ledger.session(policy, who)
    reader.append(make_task(1))
    reader.append(make_task(2).model_copy(update={"task_family": "something_else"}))
    key = "ghp_" + "a1B2" * 9
    outcomes = [
        SourceOutcome(
            source_ref=ref, success=True, details={"final_status": key}, observed_at=START
        )
        for ref in ("1", "2")
    ]
    early = reconcile_outcomes(reader, FAMILY, [], PROVENANCE, START, ["1"])
    assert early.overdue == [] and early.unknown_to_source == []
    found = reconcile_outcomes(reader, FAMILY, outcomes, PROVENANCE, START)
    assert (found.added, found.not_captured) == (1, ["2"])
    assert [o.details for o in reader.all(Outcome)] == [{"final_status": "[credential removed]"}]


def test_tools_run_side_by_side_are_not_taught_as_one_after_the_other() -> None:
    call = {"kind": "tool_call", "tool_name": "x", "tool_args": {}}
    row = Row(
        row_id="r",
        family="f",
        task_id="t",
        outcome_id="o",
        event_ids=(),
        fields={"inputs": {}, "steps": [call, call], "success": True},
    )
    with pytest.raises(AutoNodeError, match="calls_at_once"):
        demonstration(SPEC, row)
