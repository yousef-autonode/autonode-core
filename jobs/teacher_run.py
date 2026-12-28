"""What was asked of the teacher. The jobs distill and distill_tokens must agree on it."""

from typing import Any

# The teacher gets through about 30 a minute.
PRACTICE_CASES = 1200
TEACHER_PATH = "models/qwen3.8-27b.json"
# Told to the teacher only. The student has to learn to do this without being asked.
TEACHER_INSTRUCTIONS = (
    "Before you change a record, order something or close a request, write one short sentence "
    "that says what is asked for, whose record it would change, and who sent the request."
)
# The first try is the teacher's best guess. Only failed cases are tried again.
RETRY_SEEDS = (1, 2)


def rounds() -> list[Any]:
    from autonode_core.models import Decoding

    return [Decoding(), *(Decoding(temperature=0.7, seed=seed) for seed in RETRY_SEEDS)]


def asked(cases: list[Any], teacher: str) -> dict[str, Any]:
    """Everything that decides the teacher's attempts. The folder they are kept in is named after
    it."""
    from autonode_core.contracts.base import digest_of

    return {
        "teacher": teacher,
        "instructions": TEACHER_INSTRUCTIONS,
        "rounds": [decoding.model_dump() for decoding in rounds()],
        "cases": digest_of([case.model_dump(mode="json") for case in cases]),
    }
