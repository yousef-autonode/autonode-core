"""Collects a teacher model's attempts at training cases and checks each one."""

import json
from collections.abc import Callable, Mapping, Sequence
from itertools import zip_longest
from pathlib import Path
from typing import Any

from autonode_core import progress
from autonode_core.environments import Case, Receipt, Simulator
from autonode_core.errors import ContractError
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
        told = instruct(messages, note) if note else messages
        return self._engine.generate(told, tools, decoding)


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


def saved_attempts(
    folder: Path,
    cases: Sequence[Case],
    attempt: Callable[[Sequence[Case]], tuple[list[Receipt], list[int]]],
    saved: Callable[[], None],
    batch: int = 150,
) -> tuple[list[Receipt], list[int]]:
    """Work through the cases in batches and keep each one, so a run cut short can continue.

    The folder must belong to these cases and settings alone. saved is called after every batch.
    """
    folder.mkdir(parents=True, exist_ok=True)
    receipts: list[Receipt] = []
    totals: list[int] = []
    batches = {
        folder / f"{start:06}-{batch}.json": cases[start : start + batch]
        for start in range(0, len(cases), batch)
    }
    # Further rounds on failed cases come on top, so the estimate is a little low.
    progress.expect(sum(len(chosen) for place, chosen in batches.items() if not place.exists()))
    for place, chosen in batches.items():
        if place.exists():
            stored = json.loads(place.read_text())
            done = [Receipt.model_validate_json(line) for line in stored["receipts"]]
            right = stored["right"]
        else:
            done, right = attempt(chosen)
            lines = [receipt.model_dump_json() for receipt in done]
            # Written under another name first, so a run cut off here leaves no half a file.
            unfinished = place.with_suffix(".part")
            unfinished.write_text(json.dumps({"receipts": lines, "right": right}))
            unfinished.replace(place)
            saved()
        if [r.case_id for r in done] != [c.case_id for c in chosen]:
            raise ContractError("wrong_attempts", f"{place.name} holds attempts at other cases")
        receipts += done
        totals = [a + b for a, b in zip_longest(totals, right, fillvalue=0)]
    return receipts, totals


def _good(score: CaseScore) -> bool:
    return score.success and not (score.errors or score.invalid or score.missed)
