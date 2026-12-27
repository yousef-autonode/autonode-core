import time
from datetime import timedelta
from typing import Any

import pytest
from bench import START, capture, store_outcome, store_task, succeeded
from conftest import PROVENANCE

from autonode_core.capture import Recorder, reconstruct
from autonode_core.contracts import EventKind, Outcome, Revocation, Task
from autonode_core.environments import Fault
from autonode_core.store import Session
from autonode_testbench.helpdesk import careful_agent, generate_cases, hasty_agent

CASE = next(
    c for c in generate_cases(1, 200) if c.faults.get("order_item") is Fault.TIMEOUT_AFTER_EFFECT
)


def test_a_task_with_a_retry_and_a_delayed_correction_is_rebuilt(
    reader: Session, curator: Session
) -> None:
    task, first, _ = capture(reader, CASE, hasty_agent, "1")
    again, second, _ = capture(reader, CASE, careful_agent, "2")
    assert again.record_id == task.record_id, "the same request must stay one task"
    assert len(reader.all(Task)) == 1

    wrong = store_outcome(reader, task, True)
    corrected = Outcome(
        scope_id=task.scope_id,
        provenance=PROVENANCE,
        revision=2,
        supersedes=wrong.record_id,
        task_id=task.record_id,
        success=succeeded(first),
        observed_at=START + timedelta(days=2),
    )
    reader.append(corrected)

    rebuilt = reconstruct(curator, task.record_id)
    assert rebuilt.trainable, rebuilt.problems
    assert rebuilt.outcome == corrected and corrected.is_late(task)
    for (_, events), result in zip(rebuilt.attempts.items(), (first, second), strict=True):
        calls = [e.payload["tool_args"] for e in events if e.kind is EventKind.TOOL_CALL]
        assert calls == [s.action.arguments for s in result.receipt.steps]
        results = [e.payload["status"] for e in events if e.kind is EventKind.TOOL_RESULT]
        assert results == [s.result.status for s in result.receipt.steps]


def test_no_outcome_or_a_revocation_prevents_training(reader: Session, curator: Session) -> None:
    task, _, _ = capture(reader, CASE, careful_agent)
    assert reconstruct(curator, task.record_id).problems == ("no outcome",)
    store_outcome(reader, task, True)
    assert reconstruct(curator, task.record_id).trainable
    reader.append(
        Revocation(
            scope_id=task.scope_id,
            provenance=PROVENANCE,
            task_id=task.record_id,
            reason="customer request",
        )
    )
    assert reconstruct(curator, task.record_id).problems == ("permission revoked",)


@pytest.mark.parametrize("lost", range(6))
def test_any_missing_event_prevents_training(reader: Session, curator: Session, lost: int) -> None:
    task = store_task(reader, CASE)
    store_outcome(reader, task, True)
    recorder = Recorder(reader, task.record_id, "a", PROVENANCE)
    for name in ("one", "two"):
        recorder.record(EventKind.TOOL_CALL, {"tool_name": name, "tool_args": {}})
        recorder.record(EventKind.TOOL_RESULT, {"status": "ok", "result": None})
    recorder.end("finished")
    if lost < 5:
        del recorder._queue[lost]
    recorder.flush()
    assert reconstruct(curator, task.record_id).trainable is (lost == 5)


def test_an_outage_never_blocks_or_breaks_the_live_task(
    reader: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = store_task(reader, CASE)
    recorder = Recorder(reader, task.record_id, "a", PROVENANCE, capacity=100)
    healthy = reader.append

    def down(*args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("store unavailable")

    monkeypatch.setattr(reader, "append", down)
    started = time.perf_counter()
    for _ in range(500):
        recorder.record(EventKind.TOOL_CALL, {"tool_name": "x", "tool_args": {}})
    per_event = (time.perf_counter() - started) / 500
    assert per_event < 0.005
    assert not recorder.flush()
    assert (recorder.pending, recorder.stats.dropped) == (100, 400), "memory stays bounded"

    monkeypatch.setattr(reader, "append", healthy)
    assert recorder.flush()
    assert (recorder.pending, recorder.stats.stored) == (0, 100)


def test_a_crash_after_writing_does_not_duplicate_events(reader: Session) -> None:
    task = store_task(reader, CASE)
    recorder = Recorder(reader, task.record_id, "a", PROVENANCE)
    recorder.record(EventKind.TOOL_CALL, {"tool_name": "x", "tool_args": {}})
    event = recorder._queue[0]
    reader.append(event)
    assert recorder.flush()
    assert (recorder.stats.stored, recorder.stats.duplicates) == (0, 1)
    assert reader.events(task.record_id) == [event]


def test_an_event_the_policy_forbids_is_counted_and_not_retried(
    reader: Session, curator: Session
) -> None:
    task = store_task(reader, CASE)
    store_outcome(reader, task, True)
    recorder = Recorder(reader, task.record_id, "a", PROVENANCE)
    recorder.record(EventKind.MODEL_RESPONSE, {"hidden_reasoning": "private"})
    recorder.end("finished")
    assert recorder.flush()
    assert recorder.stats.refused == 1
    assert not reconstruct(curator, task.record_id).trainable
