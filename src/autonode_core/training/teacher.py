"""Collects a teacher model's attempts at training cases and checks each one."""

from collections.abc import Mapping, Sequence
from typing import Any

from autonode_core.environments import Case, Receipt, Simulator
from autonode_core.evaluation import CaseScore, Grader, grade_all
from autonode_core.models import Decoding, Engine, Generation, run_cases
from autonode_core.models.engine import Message
from autonode_core.workflows import TaskSpec


class Instructed:
    """An engine whose model is given extra instructions. Nothing else ever sees them.

    Attempts record what was said and done, not the prompt, so training data cannot contain them.
    """

    def __init__(self, engine: Engine, extra: str) -> None:
        self._engine, self._extra = engine, extra

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        return self._engine.generate(instruct(messages, self._extra), tools, decoding)


class Corrected:
    """An engine whose model sees the reviewer's note on the very request it is working on."""

    def __init__(self, engine: Engine, notes: Mapping[str, str]) -> None:
        # Keyed by the opening user message, which is what an engine can see of a case.
        self._engine, self._notes = engine, notes

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]], decoding: Decoding
    ) -> Generation:
        note = self._notes[messages[1]["content"]]
        return self._engine.generate(instruct(messages, note), tools, decoding)


def instruct(messages: list[Message], extra: str) -> list[Message]:
    """Add to the system message, leaving the original conversation as it was."""
    first, *rest = messages
    return [{**first, "content": f"{first['content']}\n\n{extra}"}, *rest]


def teacher_attempts(
    spec: TaskSpec,
    simulator: Simulator,
    grader: Grader,
    cases: Sequence[Case],
    engine: Engine,
    decodings: Sequence[Decoding],
    parallel: int = 32,
) -> tuple[list[Receipt], list[int]]:
    """Try each case with the first settings, then only the failed ones with the next.

    Returns the last attempt at every case, right or wrong, and how many each round got right.
    """
    latest: dict[str, Receipt] = {}
    waiting, right = list(cases), []
    for decoding in decodings:
        if not waiting:
            break
        run = run_cases(spec, simulator, waiting, engine, decoding, parallel=parallel)
        latest |= {receipt.case_id: receipt for receipt in run.receipts}
        scores = {score.case_id: score for score in grade_all(grader, run.receipts)}
        failed = [c for c in waiting if not _good(scores[c.case_id])]
        right.append(len(waiting) - len(failed))
        print(f"{right[-1]} of {len(waiting)} right in round {len(right)}", flush=True)
        waiting = failed
    return [latest[case.case_id] for case in cases], right


def _good(score: CaseScore) -> bool:
    return score.success and not score.errors and not score.invalid
