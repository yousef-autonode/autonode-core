"""What the test bench needs to know about one kind of work."""

from collections.abc import Callable
from dataclasses import dataclass

from autonode_core.environments import Action, Case, Simulator, View
from autonode_core.evaluation.grading import Grader
from autonode_core.workflows import TaskSpec


@dataclass(frozen=True)
class Family:
    spec: Callable[[], TaskSpec]
    simulator: Callable[[], Simulator]
    # Judges tests and releases. Nothing that is trained on may pass through it.
    grader: Callable[[], Grader]
    # Judges practice, and picks the attempts to learn from.
    reward: Callable[[], Grader]
    # Makes demonstrations, and is told the answer.
    expert: Callable[[Case], Callable[[View], Action]]
    # The note a reviewer would write under a practice case.
    correction: Callable[[Case], str]
    # The part of a case identifier that says how it was made, for reports.
    label: Callable[[str], str]
    # The inputs that make two cases the same request.
    duplicate_on: tuple[str, ...]
    # Why the expert's answer is right, where the answer does not say it.
    explain: Callable[[Case], str] = lambda case: ""
